"""Shared worker options, kept opt-in so the ordinary FP32 path stays reproducible."""
from .model import Decoder, ROOT
from .scheduler import Scheduler, MODEL


def add_runtime_options(parser):
    parser.add_argument("--weights", choices=["fp32", "int8"], default="fp32",
                        help="CPU linear weight format")
    parser.add_argument("--draft", type=int, choices=range(9), default=0,
                        help="look up to this many prompt tokens ahead, 0 disables")


def scheduler_from(args, slots=4):
    model_name = getattr(args, "model", MODEL)
    root = ROOT if model_name == MODEL else ROOT.parent / model_name
    if args.weights == "int8":
        if args.draft:
            raise ValueError("prompt lookup verification is currently FP32 only")
        from .quantized import QuantizedDecoder
        decoder = QuantizedDecoder(slots=slots, root=root)
        if decoder.backend == "fp32":
            raise RuntimeError("INT8 kernel unavailable on this build")
    else:
        decoder = Decoder(slots=slots, root=root)
    return Scheduler(decoder, args.draft, args.weights, model_name, root)
