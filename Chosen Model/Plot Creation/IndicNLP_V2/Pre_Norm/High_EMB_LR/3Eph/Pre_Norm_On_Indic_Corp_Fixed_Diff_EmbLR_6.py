# %% [markdown]
# # Import

# %%
import torch
import Trainer_CLT as Trainer
from transformers import AutoTokenizer
import BertEnchoder_Pre_Norm_Fixed as BertEnchoder_Pre_Norm
import pickle

# %% [markdown]
# # Tokenizxer

# %%
tzer = AutoTokenizer.from_pretrained("/workspace/CseBlueNlpTokeniser")

# %%
tzer

# %% [markdown]
# # Data Loader

# %%
data = torch.load("/workspace/Indic_Corp_Torch_Token_Data_CSNlpBlue_Split.pth")

# %%
train = data['Train']
test = data['Test']

# %%
print(train.keys(),test.keys())

# %%
print(train['input_ids'][:20])
print(train['attention_mask'][:20])

# %%
print(test['input_ids'][:20])
print(test['attention_mask'][:20])

# %%
train_data = torch.utils.data.TensorDataset(train['input_ids'], train['attention_mask'])
test_data = torch.utils.data.TensorDataset(test['input_ids'], test['attention_mask'])

# %%
train_data_loder = torch.utils.data.DataLoader(train_data, batch_size=96*4, shuffle=True, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)
test_data_loder = torch.utils.data.DataLoader(test_data, batch_size=96*4, shuffle=False, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)

# %%
del train_data
del test_data

# %%
len(train_data_loder),len(test_data_loder)

# %% [markdown]
# # Model And Training Para Meteres

# %%
epochs = 3
back_step_every = 16 / 4
steps = int(epochs * int((len(train_data_loder) / back_step_every) + int((len(train_data_loder) % back_step_every) != 0)))
w_steps = max(1, int(steps * 0.01))
c_steps1 = int(max(1,(steps - w_steps)))

start_lr = 4.5e-3
start_lr_alt_params = start_lr * 10
cosin_1_end = 1e-4
start_factor = 1e-1

# %%
model_name = "Model_Pre_Norm_Fixed_Diff_EmbLR_1"
model = BertEnchoder_Pre_Norm.EncoderOnly(vocabSize=tzer.vocab_size,embedDim=288,numHeads=6,numLayers=18,numPosEmbeading=128,padIdx=0)
device = torch.device('cuda')
model = model.to(device)
print(model)

# %% [markdown]
# # Train Functions and Classes \_\_init__

# %%
loss = Trainer.Loss_Class(torch.nn.CrossEntropyLoss())

# %%
standerd_params = []
alt_params = set([model.MLM.Pread.weight, model.Embead.Embead.weight])
print(len(alt_params))
for module_idx, module in enumerate([model.MLM, model.Blocks, model.Embead]):
    for p in module.parameters():
        if p not in alt_params:
            standerd_params.append(p) 
        else:
            print("Skipped param of shape:",p.shape,"in module",module_idx)
            
optim = torch.optim.AdamW([{"params":standerd_params,"lr":start_lr},
                           {"params":list(alt_params),"lr":start_lr_alt_params}],
                          betas=(0.9,0.95),weight_decay=1e-3,fused=True)

optim = Trainer.Optimizer_Class(optim, step_every=back_step_every)

# %%
Cosine1 = torch.optim.lr_scheduler.CosineAnnealingLR(optim.optim,T_max=c_steps1,eta_min= cosin_1_end)
warmup = torch.optim.lr_scheduler.LinearLR(optim.optim,start_factor=start_factor, total_iters=w_steps)

scheduler = torch.optim.lr_scheduler.SequentialLR(optim.optim,[warmup, Cosine1], milestones=[w_steps])

scheduler = Trainer.Scheduler_Class(scheduler,back_step_every)

# %%
from importlib import reload

# %%
reload(Trainer)

# %%
ff = Trainer.Forward_Class(mask_id=4, change_prob=.2, p_rand = .1, p_unchanged= .1)

# %%
Trainer_Class = Trainer.Trainer(model=model,accuracy_func=Trainer.accuracy_func,forward_func=ff,loss_class=loss,optimizer_class=optim,save_func=Trainer.save,scheduler_class=scheduler,user_metrics_class=Trainer.User_Metrices())

# %% [markdown]
# # Training and Results

# %%
accu_and_loss = Trainer_Class.train(epochs=epochs,train_data=train_data_loder,test_data=test_data_loder,disable_pbar = True,enable_bf16=True,
                                    enable_validation_bf16=True, save_name = model_name)

# %%
print("\n\n\nTrain Accuracy and Losses")
for d in accu_and_loss[0]:
    print(d)
print("\nTest Accuracy and Losses")
for d in accu_and_loss[1]:
    print(d)

# %%
with open(f"{model_name}_accuracy_and_loss.plk",'wb') as f:
    pickle.dump(obj=accu_and_loss,file=f)

# %%
print("\nSteps Acuracy Logs:")
for t in Trainer_Class.user_metrics_class.accu_over_steps():
    print(t)

# %%
print("\nLogs")
for t in Trainer_Class.user_metrics_class.checkpoint_metrices:
    print(t)

# %%
Trainer_Class.user_metrics_class.save(model_name)

# %%


