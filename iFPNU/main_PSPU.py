#
# main_PSPU.py
#

from baseline_runner import run
from models.PSPU import PSPU

if __name__ == '__main__':
    run('PSPU', lambda prior, prior_u, device: PSPU(prior=prior, device=device))
