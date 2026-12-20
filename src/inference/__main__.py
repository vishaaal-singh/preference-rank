"""Command-line demonstration; all inputs are synthetic or provided by the caller."""
import argparse
import json
from .engine import PreferenceRankEngine


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt",default="Explain gravity in one sentence.")
    parser.add_argument("--response-a",default="Gravity attracts objects with mass toward one another.")
    parser.add_argument("--response-b",default="Gravity is a type of light.")
    parser.add_argument("--mode",default="lightweight")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--uncalibrated",action="store_true")
    parser.add_argument("--include-pair",action="store_true")
    args=parser.parse_args()
    engine=PreferenceRankEngine(device=args.device)
    result=engine.predict(args.prompt,args.response_a,args.response_b,args.mode,not args.uncalibrated,args.include_pair)
    print(json.dumps(result.to_dict(),indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
