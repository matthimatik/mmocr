_base_ = [
    '../_base_/datasets/synth_v4.py',
    '../_base_/datasets/trudi_v2.py',
    '../_base_/default_runtime.py',
    '_base_robustscanner_resnet31.py',
]

# CPU fine-tune of the synth_v1 RobustScanner on synthetic v4 ID / size-type
# crops, mixed with TRUDI v2 crops so the real domain is not forgotten.
#
# v4 has valid ISO 6346 check digits (v3/synth_v1 mostly did not) and many
# small, far-away IDs: the ilu-localization end-to-end eval reads 14-17 px high
# IDs exactly only 48 % of the time (17-21 px: 66 %, > 21 px: 76 %).
#
# Data (see tools/dataset_converters/cta2024_to_mmocr.py and the trudi builder):
#   data/synth_v4  v4_* scenes minus the 10 ilu-localization eval scenes,
#                  --split-salt synth_v4, --no-det
#   data/trudi_v2  trudi build "v2/text_recognition[labels=id_text;
#                  type=id_iso6346,size_and_type_iso6346;
#                  text_orientation=horizontal]/mmocr"
#
# Iteration-based so the run length fits a night on a laptop CPU (no usable
# GPU): one step of 16 crops takes ~33 s with OMP_NUM_THREADS=4 and one data
# worker (8 threads / 2 workers was slower), so 1100 iterations + 4 val passes
# take ~10.5 h. That is ~0.4 epoch of the mix: a short adaptation, not a retrain.
load_from = ('D:/igd-work/8hirsch_data/mmocr/work_dirs/robustscanner_synth_v1_10e/'
             'robustscanner_resnet31_10e_synth_v1.pth')

max_iters = 1100
val_interval = 275

synth_v4_train = _base_.synth_v4_textrecog_train
synth_v4_train.pipeline = _base_.train_pipeline
trudi_train = _base_.trudi_v2_textrecog_train
trudi_train.pipeline = _base_.train_pipeline

# Validation on fixed subsets to keep each val pass to a few minutes on CPU.
synth_v4_val = _base_.synth_v4_textrecog_val
synth_v4_val.pipeline = _base_.test_pipeline
synth_v4_val.indices = 500
trudi_val = _base_.trudi_v2_textrecog_val
trudi_val.pipeline = _base_.test_pipeline
trudi_val.indices = 500

train_dataloader = dict(
    batch_size=16,
    num_workers=1,
    persistent_workers=True,
    pin_memory=False,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        datasets=[
            synth_v4_train,
            dict(type='RepeatDataset', times=5, dataset=trudi_train),
        ]))

val_dataloader = dict(
    batch_size=32,
    num_workers=2,
    persistent_workers=True,
    pin_memory=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='ConcatDataset', datasets=[synth_v4_val, trudi_val]))
test_dataloader = val_dataloader

val_evaluator = dict(dataset_prefixes=['SYNTH_V4', 'TRUDI'])
test_evaluator = val_evaluator

optim_wrapper = dict(type='OptimWrapper', optimizer=dict(type='Adam', lr=1e-4))
param_scheduler = [
    dict(type='MultiStepLR', by_epoch=False, milestones=[int(max_iters * 0.8)],
         gamma=0.1, end=max_iters)
]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters, val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=val_interval,
                    max_keep_ckpts=3, save_best='SYNTH_V4/recog/word_acc', rule='greater'))
log_processor = dict(by_epoch=False)
auto_scale_lr = dict(base_batch_size=16)
work_dir = 'D:/igd-work/mmocr/work_dirs/robustscanner_ft_synth_v4_cpu'
