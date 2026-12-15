#
# main_ImPULSeS.py
#

from baseline_runner import run
from models.ImPULSeS import ImPULSeS

if __name__ == '__main__':
    run('ImPULSeS', lambda prior, prior_u, device: ImPULSeS(prior_u=prior_u, device=device))
