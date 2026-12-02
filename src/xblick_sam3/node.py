"""xblick-sam3: SAM 3.1's open-vocabulary instance segmentation (segmenter.py) on a camera's colour stream.

    xblick-sam3 --camera test/camera [--words cup bottle "tomato soup can"] \\
                    [--boxes <camera>/boxer/detections_2d] [--history 30] \\
                    [--color <camera>/color] [--node sam3] [--threshold 0.5] [--compile max-autotune-no-cudagraphs]
                    [--resolution 672] [--local shm|cuda] [--no-download]
                    [--connect ...] [--listen ...] [--config FILE]   (default: the PC's Zenoh router)

What it segments:

* prompts: words (--words), example boxes (exemplars: every instance like the boxed one) or both, set at the start
  (--words) and at any time over the queryable ``xblick/<domain>/<camera>/<node>/prompts`` (prompts.py,
  ``xblick-sam3-prompts``),
  which also answers with the prompts now; it answers at once, also while the model works: new prompts are checked,
  answered, and segmented from the next frame on
* with --boxes, the boxes of a vision_msgs/Detection2DArray topic, e.g. Boxer's: one mask per box, that box's object
  (SAM's interactive head); each box message's frame (the colour frame of its stamp, one of the last --history) is
  segmented, prompts too: the node then runs at the pace of the boxes

and publishes, stamped as the frame and in its camera frame:

* ``<camera>/<node>/detections_2d``  vision_msgs/Detection2DArray: one detection per instance, the given boxes' first
  (in their order, each with its own hypotheses and box; boxes the head finds no object in left out), then the
  prompts' (best first, the prompt's label as class_id with its score, its box in pixels of the colour image); its id
  the instance's tracking id ("1" .. "65535"): the same object keeps its id from frame to frame (tracking.py: its mask
  overlaps its last one of the same label and kind by at least --match-iou; unseen for more than --max-missing frames,
  its id ends), and it is the instance's value in ``instances``
* ``<camera>/<node>/instances``      image stream, mono16: the instance masks as one image of the colour frame's size,
  0 where no instance is, else the instance's id (the first instance of the detections where masks overlap); the
  colour stream's camera_info; mono16, not 16UC1: REP 118 makes 16UC1 depth in millimetres (Durchblick's Rerun bridge
  shows it so). On the GPU (``cuda`` transport, Durchblick's CUDA ring) for readers on the same host, else ``raw`` or
  ``compressed`` (PNG)

A frame without instances publishes an empty array and an all-zero image (a reader's view clears). Without --boxes it
processes as fast as SAM 3.1 runs, always the newest frame; frames per second, instances per frame and the time from
frame to results go to ``/diagnostics`` (status ``sam3``) once a second.

Weights (weights.py; in the node's cache directory ~/.cache/xblick/sam3, or --weights-dir): a missing SAM 3.1 checkpoint
is downloaded at the start, before the model loads (gated: an account with access to facebook/sam3.1, logged in);
--no-download ends the node instead. ``xblick-sam3 --download-only`` only downloads and checks it (no camera, no Zenoh,
no GPU), for preparation scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import xblick as db
from xblick import mps, node, tensors, topics
from xblick import weights as xblick_weights
from xblick.camera import check_local
from xblick.history import FrameHistory
from xblick.session import add_arguments, open_from_args

from . import weights
from .prompts import PROMPTS, describe, parse

MOTIONS = ("masks", "none")  # --motion: tracking.MOTIONS (tracking.py imports torch, the node after its arguments)
FRAME_WAIT_S = 0.5  # how long a box message waits for its frame (newer than the newest received) before it is dropped


def parse_device(text: str) -> str:
    """``--device``: cuda (GPU 0) or cuda:N, as ``cuda:N``."""
    if text == "cuda":
        return "cuda:0"
    if text.startswith("cuda:") and text[5:].isdigit():
        return text
    raise argparse.ArgumentTypeError(f"{text!r}: cuda (GPU 0) or cuda:N")


def to_message(result, ids: list[int], words: list[str], header: db.Header) -> db.Detection2DArray:
    boxes, scores, labels = result.boxes.tolist(), result.score.tolist(), result.label.tolist()
    return db.Detection2DArray(header, [
        db.Detection2D(header, [db.ObjectHypothesisWithPose(db.ObjectHypothesis(words[label], score))],
                       db.BoundingBox2D(db.Pose2D(db.Point2D((x1 + x2) / 2, (y1 + y2) / 2), 0.0), x2 - x1, y2 - y1),
                       str(i))
        for i, (x1, y1, x2, y2), score, label in zip(ids, boxes, scores, labels, strict=True)])


def boxes_of(message: db.Detection2DArray) -> list[tuple[float, float, float, float]]:
    """A Detection2DArray's boxes as x1, y1, x2, y2 (pixels; theta ignored: SAM's boxes are upright)."""
    return [(d.bbox.center.position.x - d.bbox.size_x / 2, d.bbox.center.position.y - d.bbox.size_y / 2,
             d.bbox.center.position.x + d.bbox.size_x / 2, d.bbox.center.position.y + d.bbox.size_y / 2)
            for d in message.detections]


class LatestBoxes:
    """The newest Detection2DArray of a topic (``take``: once each), from Zenoh's thread; sets ``wake``."""

    def __init__(self, session, key: str, wake: threading.Event):
        self._lock = threading.Lock()
        self._message = None
        self._wake = wake
        self.received = 0
        self._subscriber = db.DetectionSubscriber(session, key, self._put)

    def _put(self, message):
        if not isinstance(message, db.Detection2DArray):
            raise TypeError(f"{type(message).__name__}: Detection2DArray (boxes in an image) expected")
        with self._lock:
            self._message = message
            self.received += 1
        self._wake.set()

    def take(self):
        self._subscriber.check()
        with self._lock:
            message, self._message = self._message, None
        return message

    def close(self):
        self._subscriber.close()


# the parameters that change while the node runs (Parameters.declare_options); every other option applies at the start
LIVE = {"threshold": {"range": (0.0, 1.0, 0.01)},
        "match_iou": {"range": (0.01, 1.0, 0.01)},
        "max_missing": {"range": (0, 300, 1), "unit": "frames"},
        "match_distance": {"range": (0.0, 5.0, 0.05), "unit": "object sizes"},
        "match_size": {"range": (1.0, 10.0, 0.1)},
        "words": {}}


def split_words(given: list[str]) -> list[str]:
    """Prompt words as the option takes them: each also comma-separated (``cup,bottle`` or ``cup "soup can"``)."""
    return [s.strip() for word in given for s in word.split(",") if s.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="xblick-sam3", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", required=True, help="the camera's base, e.g. test/camera")
    parser.add_argument("--words", nargs="*", default=[],
                        help="text prompts at the start: words, each also comma-separated, e.g. 'cup,bottle' or cup "
                             "\"soup can\" (while it runs: the parameter words, or "
                             "xblick/<domain>/<camera>/<node>/prompts with "
                             "exemplar boxes)")
    parser.add_argument("--boxes", default=None, metavar="TOPIC",
                        help="segment the boxes of this Detection2DArray topic, one mask each, e.g. "
                             "<camera>/boxer/detections_2d")
    parser.add_argument("--history", type=int, default=30,
                        help="colour frames kept for box messages and exemplar boxes to refer to (by stamp)")
    parser.add_argument("--color", default=None, help="the colour stream (default <camera>/color)")
    parser.add_argument("--node", default="sam3", help="the results' part of the topic: <camera>/<node>/...")
    parser.add_argument("--threshold", type=float, default=0.5, help="the least score of an instance")
    parser.add_argument("--match-iou", type=float, default=0.3,
                        help="the least overlap (intersection over union) of an instance's mask with an object's last "
                             "one for it to keep that object's id")
    parser.add_argument("--max-missing", type=int, default=30,
                        help="frames an object may go unseen and keep its id (it takes an instance where it is "
                             "expected: its mask moved with the image)")
    parser.add_argument("--match-distance", type=float, default=0.5,
                        help="an instance with too little overlap still keeps an object's id when its centre is at "
                             "most this many object sizes (square root of the area) from where the object is expected "
                             "and --match-size allows; 0: overlap only")
    parser.add_argument("--match-size", type=float, default=2.0,
                        help="the most an instance's area and its object's may differ (a ratio) to match by position")
    parser.add_argument("--motion", choices=MOTIONS, default="masks",
                        help="the image's motion (camera pans, tilts, drives, zooms) before the matching: masks "
                             "(estimated from the masks: one shift and scale, needs two objects seen in both frames) "
                             "or none")
    parser.add_argument("--compile", default=None, metavar="MODE",
                        help="torch.compile the networks in this mode (e.g. max-autotune-no-cudagraphs; README, "
                             "\"Speed\"); compiles before the first frame, minutes")
    parser.add_argument("--resolution", type=int, default=672,
                        help="the size frames are scaled to: 672 (half the time a frame), or SAM 3's own 1008 (README, "
                             "\"Speed\")")
    parser.add_argument("--checkpoint", default=None,
                        help="SAM 3.1's checkpoint (default: sam3.1_multiplex.pt in the node's cache directory, "
                             "~/.cache/xblick/sam3 or --weights-dir, downloaded at the first start)")
    parser.add_argument("--device", type=parse_device, default="cuda:0",
                        help="the GPU: cuda (GPU 0) or cuda:N; a GPU that cannot be used is an error (default: cuda:0)")
    xblick_weights.add_arguments(parser)  # --download-only (a mode of the command line), --no-download
    add_arguments(parser)  # --connect, --listen, --config; default: the PC's Zenoh router
    # --max-hz: at most 30 frames/s by default (0 or none: every frame)
    # --local: auto (the CUDA ring on this GPU, else shared memory), shm or cuda
    node.add_arguments(parser, max_hz=30.0, local=("auto", "shm", "cuda"))
    node.Parameters.add_arguments(parser)  # --param NAME:=VALUE, --params-file, --dump-params, --params-read-only
    args = xblick_weights.parse_args(parser, argv)  # --download-only: --camera not required
    if args.download_only:
        return weights.store_for(parser, args).download_only(
            weights.needed(args.checkpoint), options=weights.options(args))
    mps.check()  # with CUDA_MPS_PIPE_DIRECTORY (MPS meant) its daemon has to run: else stop here
    camera = topics.check_name(args.camera)
    # the options as parameters (the terminal interface shows them): read-only, but those LIVE, which the loop reads
    session = open_from_args(args)
    params = node.Parameters(session, args.node, camera)
    params.configure(args)
    params.declare_options(parser, args, live=LIVE, leave_out=("camera", "node", "download_only"))
    params.check_overrides()
    if args.history < 1:
        parser.error("--history: at least 1")
    if args.max_missing < 0 or args.match_distance < 0 or args.match_size < 1:
        parser.error("--max-missing, --match-distance: not negative; --match-size: at least 1")
    words = split_words(args.words)
    color_base = args.color or f"{camera}/color"

    # sam3's own imports: pkg_resources' deprecation (setuptools)
    node.start("xblick-sam3", ignore=["pkg_resources is deprecated"], max_hz=args.max_hz, local=args.local)
    store = weights.store_for(parser, args)  # --weights-dir, also given as a parameter
    try:
        store.ensure(weights.needed(args.checkpoint or None), download=not args.no_download,
                     options=weights.options(args))
    except xblick_weights.WeightsError as error:
        params.close()
        session.close()
        return store.fail(error)

    import torch  # noqa: PLC0415 - with the model, after the arguments are checked

    from .segmenter import Segmenter, check_prompts  # noqa: PLC0415 - loads sam3
    from .tracking import Tracker  # noqa: PLC0415

    device = torch.device(args.device)
    if device.index >= torch.cuda.device_count():  # no CUDA, or not that many GPUs: one line, never another device
        print(f"xblick-sam3: --device {args.device}: no such GPU ({torch.cuda.device_count()} visible)",
              file=sys.stderr, flush=True)
        params.close()
        session.close()
        return 1
    torch.cuda.set_device(device)
    cuda_index = device.index
    segmenter = Segmenter(words, threshold=args.threshold, device=device, compile=args.compile,
                          resolution=args.resolution, box_head=args.boxes is not None,
                          checkpoint=args.checkpoint or store.file(weights.needed()[0]))
    prompts_stamp = None  # the frame the prompts' boxes are in
    def new_tracker():
        return Tracker(min_iou=args.match_iou, max_missing=args.max_missing, max_distance=args.match_distance,
                       max_size_ratio=args.match_size, motion=args.motion)

    tracker = new_tracker()
    wake = threading.Event()
    color = db.ImageSubscriber(session, color_base, transport="auto", camera_info=True, local=args.local,
                               max_hz=args.max_hz, device=device)
    history = FrameHistory(color, args.history, wake.set)
    box_topic = topics.check_name(args.boxes) if args.boxes else None
    boxes_in = LatestBoxes(session, box_topic, wake) if box_topic else None
    prompts_key = topics.own(topics.domain_of(session), f"{camera}/{args.node}/{PROMPTS}")  # xblick/<domain>/...
    detections_pub = db.DetectionPublisher(session, topics.detections(camera, args.node, "detections_2d"),
                                           db.Detection2DArray)
    instances_pub = None  # with the first frame's camera_info: the colour camera's
    instances_key = None  # (width, height, frame) of the frames the tracks are of
    report = node.Reporter(session, camera, args.node, "xblick-sam3", max_hz=args.max_hz)
    report.watch(color)
    print(f"xblick-sam3: {color_base}" + (f" + {box_topic}" if box_topic else "")
          + f" -> {camera}/{args.node}/{{detections_2d,instances}}, prompts {segmenter.words} ({prompts_key}); "
          f"model on {args.device}", flush=True)
    counts = report.counts
    prompt_lock = threading.Lock()  # accepted, changes: the queryable's thread and the loop
    accepted = [segmenter.prompts, None]  # the prompts from the next frame on and the stamp of their boxes' frame
    changes = []  # (prompts, the frame of their boxes or None), accepted on the queryable, for the loop

    def answer(query):
        """Answers at once, in Zenoh's thread: a payload's prompts checked (without the model) and accepted, the loop
        sets them before the next frame; the answer is the prompts from then on. Errors leave them as they were."""
        try:
            payload = query.payload.to_string() if query.payload is not None else ""
            with prompt_lock:
                if payload.strip():
                    prompts, stamp = parse(json.loads(payload))
                    frame = None
                    if any(p.exemplars for p in prompts):
                        frame = (history.newest() or (None, None))[1] if stamp is None else history.at(stamp)
                        if frame is None:
                            raise ValueError(f"no colour frame {'yet' if stamp is None else f'of stamp {stamp}'} "
                                             f"(the node keeps its last {args.history})")
                    prompts = check_prompts(prompts, tuple(frame.image.shape[:2]) if frame is not None else None)
                    accepted[:] = [prompts, frame.header.stamp.to_ns() if frame is not None else None]
                    changes.append((prompts, frame))
                reply = json.dumps(describe(*accepted))
            query.reply(prompts_key, reply)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            query.reply_err(f"{type(error).__name__}: {error}")

    def apply_prompts():
        """The prompts accepted on the queryable, set in this thread (between frames); the parameter follows."""
        nonlocal prompts_stamp
        with prompt_lock:
            taken = list(changes)
            changes.clear()
        for prompts, frame in taken:
            segmenter.set_prompts(prompts, tensors.rgb(frame, device) if frame is not None else None)
            prompts_stamp = frame.header.stamp.to_ns() if frame is not None else None
            applied_words[0] = segmenter.words  # the parameter follows: it shows the prompts' names
            params.set("words", segmenter.words)
            print(f"xblick-sam3: prompts {segmenter.words}", flush=True)

    def process(frame, box_message):
        nonlocal instances_pub, instances_key, tracker
        info = color.camera_info
        if info is None or (info.height, info.width) != tuple(frame.image.shape[:2]):
            counts["no_info"] += 1  # none yet, or the camera's new model came before its frames (or after)
            return
        frame_id = info.header.frame_id or frame.header.frame_id
        key = (info.width, info.height, frame_id)
        if instances_pub is not None and key != instances_key:  # the camera came back with another size or frame
            print(f"xblick-sam3: {color_base} is now {info.width} x {info.height} in {frame_id}: the tracks start "
                  "anew (new ids)", flush=True)
            tracker = new_tracker()
            instances_pub.camera_info, instances_pub.frame_id = info, frame_id
        instances_key = key
        if instances_pub is None:
            if args.compile is not None:
                print(f"xblick-sam3: compiling ({args.compile})", flush=True)
                segmenter.warm_up(*frame.image.shape[:2])
            instances_pub = db.CameraPublisher(
                session, f"{camera}/{args.node}/instances", encoding="mono16", frame_id=frame_id,
                camera_info=info, source="sam3", cuda_device=cuda_index, labels=True, codec="png")
        started = time.monotonic()
        given = boxes_of(box_message) if box_message is not None else None
        boxes = torch.tensor(given, dtype=torch.float32).reshape(-1, 4) if given is not None else None
        result = segmenter.segment(tensors.rgb(frame, device), boxes)
        header = db.Header(frame.header.stamp, frame_id)
        found = result.box_found.tolist() if given is not None else []
        kept = [d for d, f in zip(box_message.detections, found, strict=True) if f] if given is not None else []
        box_labels = [("box", d.results[0].hypothesis.class_id if d.results else "") for d in kept]
        masks = torch.cat([result.box_masks[result.box_found], result.masks]) if given is not None else result.masks
        names = segmenter.words
        issued = tracker.issued
        ids = tracker.update(box_labels + [("prompt", names[i]) for i in result.label.tolist()], masks)
        counts["new_ids"] += tracker.issued - issued
        counts["objects"] += len(tracker.tracks)
        counts["moved"] += tracker.last_motion[2] > 0
        # ordered on this thread's stream after the masks: publish copies it once it is complete
        instances = Tracker.instances_image(ids, masks)
        instances_pub.publish(instances, stamp_ns=frame.header.stamp.to_ns(), stream=torch.cuda.current_stream(device))
        message = to_message(result, ids[len(kept):], names, header)
        message.detections[:0] = [db.Detection2D(header, d.results, d.bbox, str(i))
                                  for d, i in zip(kept, ids[:len(kept)], strict=True)]
        detections_pub.publish(message)
        counts["frames"] += 1
        counts["instances"] += len(ids)
        counts["boxes"] += len(found)
        counts["busy"] += time.monotonic() - started

    def apply_parameters():
        """The live parameters' values now, in this thread (between frames): threshold and tracking at once, new
        words as the prompts (exemplar prompts set on the prompts key give way to them)."""
        segmenter.threshold = params["threshold"]
        tracker.min_iou, tracker.max_missing = params["match_iou"], params["max_missing"]
        tracker.max_distance, tracker.max_size_ratio = params["match_distance"], params["match_size"]
        args.match_iou, args.max_missing = params["match_iou"], params["max_missing"]  # a new tracker takes them too
        args.match_distance, args.match_size = params["match_distance"], params["match_size"]
        wanted = split_words(params["words"])
        if wanted != applied_words[0]:
            applied_words[0] = wanted
            segmenter.set_prompts(wanted)
            with prompt_lock:
                accepted[:] = [segmenter.prompts, None]
            print(f"xblick-sam3: prompts {segmenter.words} (parameter words)", flush=True)

    applied_words = [words]
    queryable = session.declare_queryable(prompts_key, answer)  # answered at once, in Zenoh's thread
    pending, pending_since, last_stamp = None, 0.0, None
    try:
        while True:
            wake.wait(0.05)
            wake.clear()
            history.check()
            apply_prompts()
            apply_parameters()
            frame = (history.newest() or (None, None))[1]
            if frame is not None:
                check_local(color, args.local)
            if boxes_in is not None:
                taken = boxes_in.take()
                if taken is not None:
                    if pending is not None:
                        counts["no_frame"] += 1  # a newer one came before its frame
                    pending, pending_since = taken, time.monotonic()
                frame = None
                if pending is not None:
                    stamp = pending.header.stamp.to_ns()
                    frame = history.at(stamp)
                    if frame is None and (stamp < history.newest_stamp
                                          or time.monotonic() - pending_since > FRAME_WAIT_S):
                        counts["no_frame"] += 1  # its frame was missed or is no longer kept
                        pending = None
            elif frame is not None and frame.header.stamp.to_ns() == last_stamp:
                frame = None
            if frame is not None:
                taken_boxes, pending = pending, None
                last_stamp = frame.header.stamp.to_ns()
                process(frame, taken_boxes)
            if report.due():
                d, seconds = report.take()
                n, ms = max(d["frames"], 1), d["busy"] / max(d["frames"], 1) * 1e3
                problems = ([f"{d['no_info']} without camera_info"] if d["no_info"] else []) + \
                    ([f"{d['no_frame']} box messages without their frame"] if d["no_frame"] else [])
                waiting = None if d["frames"] else f"{color_base}: {color.describe()}" + (
                    f"; {box_topic}: {boxes_in.received} messages" if boxes_in is not None else "")
                level, message = node.state(f"{d['frames'] / seconds:.2f} frames/s", problems, waiting)
                report.publish(level, message,
                               {"frames/s": d["frames"] / seconds, "instances/frame": d["instances"] / n,
                                "new ids": d["new_ids"], "objects kept/frame": d["objects"] / n,
                                "frames with a motion estimate": d["moved"],
                                "boxes/frame": d["boxes"] / n, "ms/frame": ms, "no camera_info": d["no_info"],
                                "boxes without their frame": d["no_frame"], "prompts": ", ".join(segmenter.words)},
                               log_extra=f", {ms:.0f} ms a frame, {d['new_ids']} new ids")
    except KeyboardInterrupt:
        pass
    finally:
        history.close()  # and its subscriber
        for closable in (boxes_in, detections_pub, instances_pub, report):
            if closable is not None:
                closable.close()
        queryable.undeclare()
        params.close()
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
