#
# baseline_runner.py
#

import configparser
import logging
import os
import time

import numpy as np
import pandas as pd
import torch

from data_loaders.csv_loader import CSVDataset
from data_loaders.pu_data import create_pu_data
from models.tabular_ssl import seed_everything
from train_and_validation import validate_sarem, f1_at_prior_threshold


def prepare_pu_data_plain(path, pu_ratio, labeling_mechanism, random_state):
    """
    Identical to prepare_pu_data_plain() in main_LBE.py
    """
    dataset = CSVDataset(path)
    train, test = dataset.get_splits(random_state=random_state)
    x_train = train.dataset.X[train.indices]
    y_train = train.dataset.y[train.indices]
    loss_prior = np.mean(y_train)
    x_test = test.dataset.X[test.indices]
    y_test = test.dataset.y[test.indices]
    y_ = create_pu_data(x_train, y_train, pu_ratio, labeling_mechanism, None)
    return x_train, y_, x_test, y_test, loss_prior


def unlabeled_prior(prior, s):
    n, n_l = len(s), float(np.sum(s))
    return (prior * n - n_l) / (n - n_l)


ALL_MECHANISMS = ['SCAR', 'SAR']
ALL_PU_RATIOS = [0.25, 0.5, 0.75]


def run(model_name, make_model):
    """
    :param model_name: name used in the output paths (e.g. 'PSPU')
    :param make_model: callable (prior, prior_u, device) -> estimator with fit(X, s) and predict_proba(X)
    """
    config = configparser.ConfigParser()
    config.read('./config.ini')
    experiment_name = config['RUN']['EXPERIMENT']
    run_all = config['RUN'].getboolean('RUN_ALL', fallback=False)
    all_settings = config['RUN'].getboolean('ALL_SETTINGS', fallback=False)
    skip_existing = config['RUN'].getboolean('SKIP_EXISTING', fallback=False)
    num_runs = int(config['RUN']['NUM_RUNS'])
    device = torch.device(os.environ.get('PU_DEVICE', config['RUN']['DEVICE']))
    output = f'./output_{model_name}'
    os.makedirs(output, exist_ok=True)

    experiments = [key.upper() for key in config['DATASETS'].keys()] if run_all else [experiment_name]
    if all_settings:
        settings = [(mechanism, ratio) for mechanism in ALL_MECHANISMS for ratio in ALL_PU_RATIOS]
    else:
        settings = [(config['RUN']['LABELING_MECHANISM'], float(config['RUN']['PU_RATIO']))]

    logger = logging.getLogger(model_name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.info(f'{model_name}: {len(settings)} setting(s) x {len(experiments)} dataset(s) x {num_runs} runs '
                f'on {device}')

    jobs = [(labeling_mechanism, pu_ratio, experiment)
            for labeling_mechanism, pu_ratio in settings for experiment in experiments]
    reverse = os.environ.get('PU_REVERSE') == '1'
    if reverse:
        jobs.reverse()
        logger.info('PU_REVERSE=1: working from the last setting backwards')

    for labeling_mechanism, pu_ratio, experiment in jobs:
        setting_dir = f'{output}/{experiment}_{labeling_mechanism}_{pu_ratio}_default_{model_name}'
        results_exist = os.path.exists(f'{setting_dir}/results.csv')
        if reverse and os.path.isdir(setting_dir) and not results_exist:
            logger.info(f'Stopping at {experiment} {labeling_mechanism} {pu_ratio}: started by the forward launch')
            break
        if skip_existing and results_exist:
            logger.info(f'Skipping {experiment} {labeling_mechanism} {pu_ratio}: results.csv exists')
            continue
        finished = run_setting(model_name, make_model, logger, config['DATASETS'][experiment], experiment,
                               labeling_mechanism, pu_ratio, num_runs, device, output, setting_dir, reverse)
        if not finished:
            break


def _log_entries(path):
    """Number of setting headers in a per-setting log file (one per launch that has entered that setting)."""
    try:
        with open(path) as f:
            return f.read().count('PU_RATIO:')
    except FileNotFoundError:
        return 0


def run_setting(model_name, make_model, logger, dataset_path, experiment, labeling_mechanism, pu_ratio, num_runs,
                device, output, setting_dir, reverse=False):
    """
    All runs of one dataset under one labeling mechanism and PU ratio.
    :return: True when finished, False when a reverse launch gave the setting up to the forward launch
    """
    log_format = logging.Formatter("%(asctime)s |%(name)s| [%(levelname)-5.5s]  %(message)s")
    os.makedirs(setting_dir, exist_ok=True)
    log_path = f'{output}/{experiment}_{pu_ratio}_{labeling_mechanism}_{num_runs}_default_{model_name}.log'
    entries_before = _log_entries(log_path)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)
    logger.info(f'EXPERIMENT: {experiment}')
    logger.info(f'PU_RATIO: {pu_ratio} {labeling_mechanism} | Runs: {num_runs} | Model: {model_name}')

    def forward_launch_arrived():
        if reverse and _log_entries(log_path) > entries_before + 1:
            logger.info('The forward launch has started this setting: leaving it to that launch and stopping')
            logger.removeHandler(file_handler)
            file_handler.close()
            return True
        return False

    rows = []
    for i in range(num_runs):
        if forward_launch_arrived():
            return False
        logger.info(f'>>>>>>>>>> Run {i + 1} <<<<<<<<<<')
        X_train, y_train, X_test, y_test, loss_prior = prepare_pu_data_plain(dataset_path, pu_ratio,
                                                                             labeling_mechanism, random_state=i)
        s = y_train.flatten()
        y_test = y_test.astype(int)
        prior_u = unlabeled_prior(loss_prior, s)
        logger.info(f'Training set length: {len(X_train)} | Test set length: {len(X_test)} | '
                    f'labeled positives: {int(s.sum())} | prior: {loss_prior:.4f} | prior of U: {prior_u:.4f}')
        seed_everything(i)
        model = make_model(loss_prior, prior_u, device)
        start = time.time()
        model.fit(X_train, s)
        fit_seconds = time.time() - start
        if forward_launch_arrived():
            return False
        acc, auc, rprecision, precision, recall, pr_area, best_f1, f1_pos, f1_neg, f1_macro, scores, plot = \
            validate_sarem(X_test, y_test, model)
        plot.savefig(f'{setting_dir}/pr_{i}.png', bbox_inches='tight')
        plot.close()
        f1_pos_prior, f1_neg_prior, f1_macro_prior, threshold = f1_at_prior_threshold(y_test, scores, loss_prior)
        extra = model.extra_scores(X_test) if hasattr(model, 'extra_scores') else {}
        np.savez(f'{setting_dir}/scores_{i}.npz', y_test=np.ravel(y_test), scores=scores, threshold=threshold,
                 prior=loss_prior, prior_u=prior_u, **extra)
        logger.info(f'AUC: {auc:.4f} | AP: {pr_area:.4f} | best F1: {best_f1:.4f} | '
                    f'F1-macro@prior: {f1_macro_prior:.4f} | fit: {fit_seconds:.1f}s')
        rows.append({'run': i, 'dataset': experiment, 'pu_ratio': pu_ratio,
                     'labeling_mechanism': labeling_mechanism, 'roc_auc': auc, 'ap': pr_area, 'f1': best_f1,
                     'f1_pos_05': f1_pos, 'f1_neg_05': f1_neg, 'f1_macro_05': f1_macro,
                     'f1_pos_prior': f1_pos_prior, 'f1_neg_prior': f1_neg_prior,
                     'f1_macro_prior': f1_macro_prior, 'fit_seconds': fit_seconds})

    res = pd.DataFrame(rows)
    res.to_csv(f'{setting_dir}/results.csv', index=False)
    logger.info(f'Average | AUC: {res.roc_auc.mean():.2f} ± {res.roc_auc.std():.2f} | '
                f'AP: {res.ap.mean():.2f} ± {res.ap.std():.2f} | '
                f'F1-macro@prior: {res.f1_macro_prior.mean():.2f} ± {res.f1_macro_prior.std():.2f}')
    logger.removeHandler(file_handler)
    file_handler.close()
    return True
