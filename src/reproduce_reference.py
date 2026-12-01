"""Repeat the fixed Python reference in a new directory; preserve frozen outputs."""
from pathlib import Path
import argparse,os
from .prepare import prepare
from .train import tune
from .evaluate import evaluate,validate_results
ROOT=Path(__file__).resolve().parents[1]
def reproduce(output):
    os.chdir(ROOT);output=Path(output)
    if output.exists():raise FileExistsError('Choose a new, unused output directory')
    source=Path('data/Telco-Customer-Churn.csv')
    prepare(source,output);tune(source,output);evaluate(source,output);validate_results(source,output)
    print('Fixed reference reproduced:',output)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();reproduce(args.output)
