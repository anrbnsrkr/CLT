# %% [markdown]
# # Import

# %%
import torch
import Trainer_CLT as Trainer
from transformers import AutoTokenizer
import BertEnchoder_CLT as BertEnchoder
import pickle

# %% [markdown]
# # Tokenizxer

# %%
tzer = AutoTokenizer.from_pretrained("CseBlueNlpTokeniser")

# %%
tzer

# %% [markdown]
# # Data Loader

# %%
data = torch.load("Indic_Corp_Torch_Token_Data_CSNlpBlue_Split.pth")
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
length_train = len(train['input_ids'])
length_test = len(test['input_ids'])

# %%
train_data = torch.utils.data.TensorDataset(train['input_ids'][:int(length_train * 1)], train['attention_mask'][:int(length_train * 1)])
test_data = torch.utils.data.TensorDataset(test['input_ids'][:int(length_test * 1)], test['attention_mask'][:int(length_test * 1)])

# %%
train_data_loder = torch.utils.data.DataLoader(train_data, batch_size=96 * 2, shuffle=True, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)
test_data_loder = torch.utils.data.DataLoader(test_data, batch_size=96 * 2, shuffle=False, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)

# %%
del train_data
del test_data

# %%
len(train_data_loder),len(test_data_loder)

# %% [markdown]
# # Model And Training Para Meteres

# %%
epochs = 3
back_step_every = 16 / 2
steps = int(epochs * int((len(train_data_loder) / back_step_every) + int((len(train_data_loder) % back_step_every) != 0)))
w_steps = max(1, int(steps * 0.1))
c_steps1 = int(max(1,(steps  - w_steps)))
alpha = ((2**18)**.25)
beta = (8*18)**(-.25)

# %%
model_name = "Model_Post_Norm_Deep_Norm_Indic_Corp_2"
model = BertEnchoder.EncoderOnly(vocabSize=tzer.vocab_size,embedDim=288,numHeads=6,
                                 numLayers=18,numPosEmbeading=128,padIdx=0,
                                 Same_Weights_Out_EMbed= True,gamma=0.0,C1=alpha,C2=alpha)

for Block in model.Blocks:
    q_weight, k_weight, v_weight = Block.Attantion.in_proj_weight.chunk(3, dim=0)
    torch.nn.init.xavier_normal_(Block.Attantion.in_proj_weight, gain=1.0)
    with torch.no_grad():
        v_weight.mul_(beta)
    torch.nn.init.xavier_normal_(v_weight, gain=beta)
    torch.nn.init.xavier_normal_(Block.Attantion.out_proj.weight, gain=beta)
    torch.nn.init.xavier_normal_(Block.MLP[0].weight, gain=beta)
    torch.nn.init.xavier_normal_(Block.MLP[2].weight, gain=beta)

device = torch.device('cuda')
model = model.to(device)
print(model)

# %%
print(model.Out_Scale_List)

# %% [markdown]
# # Train Functions and Classes \_\_init__

# %%
loss = Trainer.Loss_Class(torch.nn.CrossEntropyLoss())

# %%
start_lr = 3e-3
cosin_1_end = 5e-5
start_factor = 1e-1

# %%
optim = Trainer.Optimizer_Class(torch.optim.AdamW(params=model.parameters(),betas=(0.9,0.95),
                                                                    lr=start_lr,weight_decay=1e-3,fused=True)
                                                                    ,back_step_every)

# %%
# Cosine1 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim.optim,T_0=int(steps/40),T_mult=2,eta_min= cosin_1_end)
Cosine1 = torch.optim.lr_scheduler.CosineAnnealingLR(optim.optim,T_max=c_steps1,eta_min= cosin_1_end)
warmup = torch.optim.lr_scheduler.LinearLR(optim.optim,start_factor= start_factor, total_iters=w_steps)

scheduler = torch.optim.lr_scheduler.SequentialLR(optim.optim,[warmup, Cosine1], 
                                                  milestones=[w_steps])

scheduler = Trainer.Scheduler_Class(scheduler,back_step_every)
# scheduler = None

# %%
from importlib import reload

# %%
reload(Trainer)

# %%
ff = Trainer.Forward_Class(mask_id=4, change_prob=.2, p_rand = .1, p_unchanged= .1)

# %%
Trainer_Class = Trainer.Trainer(model=model,accuracy_func=Trainer.accuracy_func,
                                forward_func=ff,loss_class=loss,optimizer_class=optim,
                                save_func=Trainer.save2,scheduler_class=scheduler,
                                user_metrics_class=Trainer.User_Metrices())

# %% [markdown]
# # Training and Results

# %%
# model.load_state_dict(weight['state_dict'])

# %%
accu_and_loss = Trainer_Class.train(epochs=epochs,train_data=train_data_loder,
                                    disable_pbar = True,test_data=test_data_loder,enable_bf16=True,
                                    enable_validation_bf16=True,save_name = model_name)

# %%
# test_accu = Trainer_Class.test(test_data=test_data_loder_100,disable_pbar=False,enable_bf16=False)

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
print("\n\n\nSteps Acuracy Logs:")
for t in Trainer_Class.user_metrics_class.accu_over_steps():
    print(t)

# %%
print("\n\n\nLogs")
for t in Trainer_Class.user_metrics_class.checkpoint_metrices:
    print(t)

# %%
Trainer_Class.user_metrics_class.save(model_name)

# %%
optim.optim.zero_grad(set_to_none=True)

# %%
import gc

gc.collect()
torch.cuda.empty_cache()

# %%
gc.collect()


