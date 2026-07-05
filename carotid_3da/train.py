if __name__ == '__main__':
    import sys
    import os
    import pathlib
    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)
import os
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from termcolor import cprint
import shutil
import time
import threading
from hydra.core.hydra_config import HydraConfig
from diffusion_policy_3d.policy.dp3 import DP3
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy_3d.model.diffusion.ema_model import EMAModel
from diffusion_policy_3d.model.common.lr_scheduler import get_scheduler
from val_visualizer import run_carotid_validation
OmegaConf.register_new_resolver('eval', eval, replace=True)
HYDRA_FULL_ERROR = 1

class TrainDP3Workspace:
    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.model: DP3 = hydra.utils.instantiate(cfg.policy)
        self.ema_model: DP3 = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except:
                self.ema_model = hydra.utils.instantiate(cfg.policy)
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=self.model.parameters())
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        if cfg.training.debug:
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 20
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
            RUN_ROLLOUT = True
            RUN_CKPT = False
            verbose = True
        else:
            RUN_ROLLOUT = True
            RUN_CKPT = True
            verbose = False
        RUN_VALIDATION = cfg.task_name == 'carotid'
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f'Resuming from checkpoint {lastest_ckpt_path}')
                self.load_checkpoint(path=lastest_ckpt_path)
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseDataset), print(f'dataset must be BaseDataset, got {type(dataset)}')
        if cfg.task_name == 'carotid':
            use_us = cfg.policy.get('use_us_img', False)
            use_wr = cfg.policy.get('use_wrench', False)
            cprint(f'[Carotid] modalities: point_cloud=True, us_img={use_us}, wrench={use_wr}', 'yellow')
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()
        val_zarr_path = OmegaConf.select(cfg, 'task.val_zarr_path', default=None)
        if cfg.task_name == 'carotid' and val_zarr_path:
            val_dataset = hydra.utils.instantiate(cfg.task.dataset, zarr_path=val_zarr_path, val_ratio=0.0, us_augment_crop_ratio=0.0)
            cprint(f'[Carotid] val_dataset from {val_zarr_path}, len={len(val_dataset)}', 'yellow')
        else:
            val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)
        lr_scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=self.optimizer, num_warmup_steps=cfg.training.lr_warmup_steps, num_training_steps=len(train_dataloader) * cfg.training.num_epochs // cfg.training.gradient_accumulate_every, last_epoch=self.global_step - 1)
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)
        env_runner: BaseRunner
        env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir)
        if env_runner is not None:
            assert isinstance(env_runner, BaseRunner)
        cfg.logging.name = str(cfg.logging.name)
        cprint('-----------------------------', 'yellow')
        cprint(f'[WandB] group: {cfg.logging.group}', 'yellow')
        cprint(f'[WandB] name: {cfg.logging.name}', 'yellow')
        cprint('-----------------------------', 'yellow')
        wandb_run = wandb.init(dir=str(self.output_dir), config=OmegaConf.to_container(cfg, resolve=True), **cfg.logging)
        wandb.config.update({'output_dir': self.output_dir})
        topk_manager = TopKCheckpointManager(save_dir=os.path.join(self.output_dir, 'checkpoints'), **cfg.checkpoint.topk)
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)
        train_sampling_batch = None
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        while self.epoch < cfg.training.num_epochs:
            step_log = dict()
            train_losses = list()
            with tqdm.tqdm(train_dataloader, desc=f'Training epoch {self.epoch}', leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    t1 = time.time()
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    if train_sampling_batch is None:
                        train_sampling_batch = batch
                    t1_1 = time.time()
                    raw_loss, loss_dict = self.model.compute_loss(batch)
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    loss.backward()
                    t1_2 = time.time()
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                    t1_3 = time.time()
                    if cfg.training.use_ema:
                        ema.step(self.model)
                    t1_4 = time.time()
                    raw_loss_cpu = raw_loss.item()
                    tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                    train_losses.append(raw_loss_cpu)
                    step_log = {'train_loss': raw_loss_cpu, 'global_step': self.global_step, 'epoch': self.epoch, 'lr': lr_scheduler.get_last_lr()[0]}
                    t1_5 = time.time()
                    step_log.update(loss_dict)
                    t2 = time.time()
                    if verbose:
                        print(f'total one step time: {t2 - t1:.3f}')
                        print(f' compute loss time: {t1_2 - t1_1:.3f}')
                        print(f' step optimizer time: {t1_3 - t1_2:.3f}')
                        print(f' update ema time: {t1_4 - t1_3:.3f}')
                        print(f' logging time: {t1_5 - t1_4:.3f}')
                    is_last_batch = batch_idx == len(train_dataloader) - 1
                    if not is_last_batch:
                        wandb_run.log(step_log, step=self.global_step)
                        self.global_step += 1
                    if cfg.training.max_train_steps is not None and batch_idx >= cfg.training.max_train_steps - 1:
                        break
            train_loss = np.mean(train_losses)
            step_log['train_loss'] = train_loss
            policy = self.model
            if cfg.training.use_ema:
                policy = self.ema_model
            policy.eval()
            if self.epoch % cfg.training.rollout_every == 0 and RUN_ROLLOUT and (env_runner is not None):
                t3 = time.time()
                runner_log = env_runner.run(policy)
                t4 = time.time()
                step_log.update(runner_log)
            if self.epoch % cfg.training.val_every == 0 and RUN_VALIDATION:
                with torch.no_grad():
                    val_losses = list()
                    val_first_batch = None
                    with tqdm.tqdm(val_dataloader, desc=f'Validation epoch {self.epoch}', leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                            if batch_idx == 0:
                                val_first_batch = batch
                            loss, loss_dict = self.model.compute_loss(batch)
                            val_losses.append(loss)
                            if cfg.training.max_val_steps is not None and batch_idx >= cfg.training.max_val_steps - 1:
                                break
                    if len(val_losses) > 0:
                        val_loss = torch.mean(torch.tensor(val_losses)).item()
                        step_log['val_loss'] = val_loss
                    if val_first_batch is not None and self.epoch % cfg.training.sample_every == 0:
                        try:
                            obs_dict = dict(val_first_batch['obs'])
                            gt_action = val_first_batch['action']
                            result = policy.predict_action(obs_dict)
                            pred_action = result['action_pred']
                            val_mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                            step_log['val_action_mse_error'] = val_mse.item()
                            del obs_dict, gt_action, result, pred_action, val_mse
                        except Exception as _e:
                            cprint(f'[val_action_mse] failed: {_e}', 'red')
                    if val_first_batch is not None:
                        del val_first_batch
            if self.epoch % cfg.training.sample_every == 0:
                with torch.no_grad():
                    batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                    obs_dict = dict(batch['obs'])
                    gt_action = batch['action']
                    result = policy.predict_action(obs_dict)
                    pred_action = result['action_pred']
                    mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log['train_action_mse_error'] = mse.item()
                    del batch
                    del obs_dict
                    del gt_action
                    del result
                    del pred_action
                    del mse
            if cfg.task_name == 'carotid' and (self.epoch > 500 and self.epoch % 1000 == 0):
                try:
                    val_log = run_carotid_validation(policy=policy, dataset_obj=dataset, device=device, epoch=self.epoch, output_dir=str(self.output_dir), n_obs_steps=cfg.n_obs_steps)
                    step_log.update(val_log)
                except Exception as e:
                    cprint(f'[Val] Carotid validation failed: {e}', 'red')
                    import traceback
                    traceback.print_exc()
            if env_runner is None:
                step_log['test_mean_score'] = -train_loss
            if self.epoch % cfg.training.checkpoint_every == 0 and cfg.checkpoint.save_ckpt:
                if cfg.checkpoint.save_last_ckpt:
                    self.save_checkpoint()
                if cfg.checkpoint.save_last_snapshot:
                    self.save_snapshot()
                metric_dict = dict()
                for key, value in step_log.items():
                    new_key = key.replace('/', '_')
                    metric_dict[new_key] = value
                topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                if topk_ckpt_path is not None:
                    self.save_checkpoint(path=topk_ckpt_path)
            policy.train()
            wandb_run.log(step_log, step=self.global_step)
            self.global_step += 1
            self.epoch += 1
            del step_log

    def eval(self):
        cfg = copy.deepcopy(self.cfg)
        lastest_ckpt_path = self.get_checkpoint_path(tag='latest')
        if lastest_ckpt_path.is_file():
            cprint(f'Resuming from checkpoint {lastest_ckpt_path}', 'magenta')
            self.load_checkpoint(path=lastest_ckpt_path)
        env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir) if cfg.task.env_runner is not None else None
        policy = self.model
        if cfg.training.use_ema:
            policy = self.ema_model
        policy.eval()
        policy.cuda()
        if env_runner is not None:
            assert isinstance(env_runner, BaseRunner)
            runner_log = env_runner.run(policy)
            cprint(f'---------------- Eval Results --------------', 'magenta')
            for key, value in runner_log.items():
                if isinstance(value, float):
                    cprint(f'{key}: {value:.4f}', 'magenta')
            return
        cprint(f'---------------- Eval Results (real-robot, no env_runner) --------------', 'magenta')
        dataset: BaseDataset = hydra.utils.instantiate(cfg.task.dataset)
        if hasattr(dataset, 'get_validation_dataset'):
            val_dataset = dataset.get_validation_dataset()
            cprint(f'using val subset: {len(val_dataset)} samples', 'cyan')
        else:
            val_dataset = dataset
            cprint(f'no val subset, using full dataset: {len(val_dataset)} samples', 'cyan')
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=cfg.dataloader.batch_size, shuffle=False, num_workers=0, pin_memory=True)
        normalizer = dataset.get_normalizer()
        policy.set_normalizer(normalizer)
        total_mse, total_loss, n_seen = (0.0, 0.0, 0)
        with torch.no_grad():
            for batch in val_loader:
                batch = dict_apply(batch, lambda x: x.to(policy.device, non_blocking=True))
                loss, loss_dict = policy.compute_loss(batch)
                total_loss += float(loss) * batch['action'].shape[0]
                obs_dict = {k: v[:, :cfg.n_obs_steps] for k, v in batch['obs'].items()}
                pred = policy.predict_action(obs_dict)
                pred_action = pred['action_pred']
                gt_action = batch['action']
                mse = torch.nn.functional.mse_loss(pred_action, gt_action).item()
                total_mse += mse * batch['action'].shape[0]
                n_seen += batch['action'].shape[0]
        cprint(f'  n_samples         : {n_seen}', 'magenta')
        cprint(f'  reconstruction loss: {total_loss / max(n_seen, 1):.5f}', 'magenta')
        cprint(f'  sample MSE         : {total_mse / max(n_seen, 1):.5f}', 'magenta')

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def save_checkpoint(self, path=None, tag='latest', exclude_keys=None, include_keys=None, use_thread=False):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)
        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {'cfg': self.cfg, 'state_dicts': dict(), 'pickles': dict()}
        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                if key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        if use_thread:
            self._saving_thread = threading.Thread(target=lambda: torch.save(payload, path.open('wb'), pickle_module=dill))
            self._saving_thread.start()
        else:
            torch.save(payload, path.open('wb'), pickle_module=dill)
        del payload
        torch.cuda.empty_cache()
        return str(path.absolute())

    def get_checkpoint_path(self, tag='latest'):
        if tag == 'latest':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        elif tag == 'best':
            checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
            all_checkpoints = os.listdir(checkpoint_dir)
            best_ckpt = None
            best_score = -10000000000.0
            for ckpt in all_checkpoints:
                if 'latest' in ckpt:
                    continue
                score = float(ckpt.split('test_mean_score=')[1].split('.ckpt')[0])
                if score > best_score:
                    best_ckpt = ckpt
                    best_score = score
            return pathlib.Path(self.output_dir).joinpath('checkpoints', best_ckpt)
        else:
            raise NotImplementedError(f'tag {tag} not implemented')

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()
        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])

    def load_checkpoint(self, path=None, tag='latest', exclude_keys=None, include_keys=None, **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open('rb'), pickle_module=dill, map_location='cpu')
        self.load_payload(payload, exclude_keys=exclude_keys, include_keys=include_keys)
        return payload

    @classmethod
    def create_from_checkpoint(cls, path, exclude_keys=None, include_keys=None, **kwargs):
        payload = torch.load(open(path, 'rb'), pickle_module=dill)
        instance = cls(payload['cfg'])
        instance.load_payload(payload=payload, exclude_keys=exclude_keys, include_keys=include_keys, **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open('wb'), pickle_module=dill)
        return str(path.absolute())

    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, 'rb'), pickle_module=dill)

@hydra.main(version_base=None, config_path=str(pathlib.Path(__file__).parent.joinpath('diffusion_policy_3d', 'config')))
def main(cfg):
    workspace = TrainDP3Workspace(cfg)
    workspace.run()
if __name__ == '__main__':
    main()
