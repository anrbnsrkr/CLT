#!/usr/bin/env python
# coding: utf-8

# # Import

# In[1]:


import torch
import Trainer_CLT as Trainer
from transformers import AutoTokenizer
import BertEnchoder_CLT as BertEnchoder
import pickle


# # Tokenizxer

# In[2]:


tzer = AutoTokenizer.from_pretrained("/workspace/CseBlueNlpTokeniser")


# In[3]:


tzer


# # Data Loader

# In[4]:


data = torch.load("/workspace/Indic_Corp_Torch_Token_Data_CSNlpBlue_Split.pth")
train = data['Train']
test = data['Test']


# In[5]:


print(train.keys(),test.keys())


# In[6]:


print(train['input_ids'][:20])
print(train['attention_mask'][:20])


# In[7]:


print(test['input_ids'][:20])
print(test['attention_mask'][:20])


# In[8]:


length_train = len(train['input_ids'])
length_test = len(test['input_ids'])


# In[9]:


train_data = torch.utils.data.TensorDataset(train['input_ids'][:int(length_train * 1)], train['attention_mask'][:int(length_train * 1)])
test_data = torch.utils.data.TensorDataset(test['input_ids'][:int(length_test * 1)], test['attention_mask'][:int(length_test * 1)])


# In[10]:


train_data_loder = torch.utils.data.DataLoader(train_data, batch_size=96*4, shuffle=True, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)
test_data_loder = torch.utils.data.DataLoader(test_data, batch_size=96*4, shuffle=False, pin_memory=True,persistent_workers=True,num_workers=8,prefetch_factor=2)


# In[11]:


del train_data
del test_data


# In[12]:


len(train_data_loder),len(test_data_loder)


# # Model And Training Para Meteres

# In[13]:


epochs = 10
back_step_every = 16/4
steps = int(epochs * int((len(train_data_loder) / back_step_every) + int((len(train_data_loder) % back_step_every) != 0)))
w_steps = max(1, int(steps * 0.01))
c_steps1 = int(max(1,steps - w_steps))


# In[14]:


start_lr = 4.5e-3
start_lr_alt_params = start_lr * 10
cosin_1_end = 5e-5
start_factor = 1e-1


# In[15]:


gamma = .75
C1 = 1.5
C2 = 4.5


# In[16]:


model_name = "Model_Post_Norm_CLT_Twice_EmbLR_4"
model = BertEnchoder.EncoderOnly(vocabSize=tzer.vocab_size,embedDim=288,numHeads=6,
                                 numLayers=18,numPosEmbeading=128,padIdx=0,
                                 Same_Weights_Out_EMbed= True,gamma=gamma,
                                 C1=C1,C2=C2)
device = torch.device('cuda')
model = model.to(device)
print(model)


# In[17]:


print(model.Out_Scale_List)


# In[18]:


tokens = torch.sum
num_el = 0
for p in model.parameters():
    num_el += p.numel()
total_train_tokens = torch.sum(~train["attention_mask"]).item()
print("Total Params", num_el)
print("Total Train tokens",total_train_tokens)
print("Param, Token ratio 1 :",total_train_tokens/num_el)


# # Train Functions and Classes \_\_init__

# In[19]:


loss = Trainer.Loss_Class(torch.nn.CrossEntropyLoss())


# In[20]:


print("Same MLM and Embead weight:",model.MLM.Pread.weight is model.Embead.Embead.weight)


# In[21]:


standerd_params = []
alt_params = set([model.MLM.Pread.weight, model.Embead.Embead.weight,model.Embead.PosEmbead.weight])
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

optim = Trainer.Optimizer_Class_CLT_GradScale(optim, step_every=back_step_every)


# In[22]:


Cosine1 = torch.optim.lr_scheduler.CosineAnnealingLR(optim.optim,T_max=c_steps1,eta_min= cosin_1_end)
warmup = torch.optim.lr_scheduler.LinearLR(optim.optim,start_factor= start_factor, total_iters=w_steps)

scheduler = torch.optim.lr_scheduler.SequentialLR(optim.optim,[warmup, Cosine1],
                                                  milestones=[w_steps])

scheduler = Trainer.Scheduler_Class(scheduler,step_every=back_step_every)


# In[23]:


from importlib import reload


# In[24]:


reload(Trainer)


# In[25]:


ff = Trainer.Forward_Class(mask_id=4, change_prob=.2, p_rand = .1, p_unchanged= .1)


# In[26]:


Trainer_Class = Trainer.Trainer(model=model,accuracy_func=Trainer.accuracy_func,
                                forward_func=ff,loss_class=loss,optimizer_class=optim,
                                save_func=Trainer.save2,scheduler_class=scheduler,
                                user_metrics_class=Trainer.User_Metrices())


# # Training and Results

# In[27]:


accu_and_loss = Trainer_Class.train(epochs=epochs,train_data=train_data_loder,
                                    disable_pbar = True,test_data=test_data_loder,enable_bf16=True,
                                    enable_validation_bf16=True,save_name = model_name)


# In[ ]:


# test_accu = Trainer_Class.test(test_data=test_data_loder_100,disable_pbar=False,enable_bf16=False)


# In[ ]:


print("\n\n\nTrain Accuracy and Losses")
for d in accu_and_loss[0]:
    print(d)
print("\nTest Accuracy and Losses")
for d in accu_and_loss[1]:
    print(d)


# In[ ]:


with open(f"{model_name}_accuracy_and_loss.plk",'wb') as f:
    pickle.dump(obj=accu_and_loss,file=f)


# In[28]:


print("\n\n\nSteps Acuracy Logs:")
for t in Trainer_Class.user_metrics_class.accu_over_steps():
    print(t)


# In[29]:


print("\n\n\nLogs")
for t in Trainer_Class.user_metrics_class.checkpoint_metrices:
    print(t)


# In[ ]:


Trainer_Class.user_metrics_class.save(model_name)


# In[ ]:


optim.optim.zero_grad(set_to_none=True)


# In[ ]:


import gc

gc.collect()
torch.cuda.empty_cache()


# In[ ]:


gc.collect()

