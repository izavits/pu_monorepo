#
# main_WConPU.py
#

from baseline_runner import run
from models.WConPU import WConPU

if __name__ == '__main__':
    run('WConPU', lambda prior, prior_u, device: WConPU(prior=prior, prior_u=prior_u, device=device))
