import os

os.environ['CUDA_VISIBLE_DEVICES'] = '6,7'

import time
import shutil
import wandb
import pandas as pd
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
from torch.utils.data import Dataset
from tensorboardX import SummaryWriter
from sklearn.metrics import roc_auc_score
from model import *
from dataset import HistCT
from util import *
from sklearn.metrics import roc_curve


# run = wandb.init(project="ct_combine_histology_five_index")
# config = run.config

# hyper-parameters
config = {
         "bs": 1,
         "lr": 5e-4,
         "epoch": 100,
         "alpha": 0.5,
         "accumulate": 16,
         "arch_name": 'eval_five_index'
        }
def validate(val_loader, model, criterion, epoch, tf_writer=None):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    # switch to evaluate mode
    model.eval()
    all_labels = []
    all_probs = []
    all_logits = []
    all_file_names = []

    end = time.time()
    with torch.no_grad():
        for i, (ct, hist,mask, label,file_name) in enumerate(val_loader):
            
            input_ct = torch.autograd.Variable(ct).cuda()
            input_mask = torch.autograd.Variable(mask).cuda()
            input_hist = torch.autograd.Variable(hist).cuda()
            target = torch.autograd.Variable(label).long().cuda()

            # compute output
            logits,attn, y_prob1, y_prob = model(input_ct, input_hist,input_mask)
            # logits, attn, y_prob1, y_prob = model(input_ct, input_hist, input_mask)
            all_file_names.extend(file_name)
            all_probs.extend(y_prob1.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
            file_name = file_name[0]
            loss = criterion(logits, target)

            sigmoid = torch.nn.Sigmoid()
            probabilities = sigmoid(logits)
            # 对于二分类任务，我们可以取第二个值(索引为1)作为正类的概率
            positive_class_prob = probabilities[0][1].item()

            # 根据阈值决定预测的类别，这里假设阈值是0.5
            threshold = 0.5
            prediction = 1 if positive_class_prob >= threshold else 0

            if prediction == label == 0:
                print(file_name)

            # measure accuracy and record loss
            prec1 = accuracy(logits.data, target, topk=(1,))

            losses.update(loss.item(), input_ct.size(0))
            top1.update(prec1[0].item(), input_ct.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % 40 == 0:
                output = ('Test: [{0}/{1}]\t'
                          'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                          'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                          'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'.format(
                    i, len(val_loader), batch_time=batch_time, loss=losses,
                    top1=top1))
                print(output)
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    scores = [int(min(max(0, (x[1]-x[0])/(max(all_logits)[1]-min(all_logits)[0])*10), 10)) for x in all_logits]
    df = pd.DataFrame({
        'file_name': all_file_names,
        'Label': all_labels,
        'FPR': [fpr.tolist()[i] for i in range(len(all_labels))],
        'TPR': [tpr.tolist()[i] for i in range(len(all_labels))],
        'Threshold': [thresholds.tolist()[i] for i in range(len(all_labels))],
        'Probability': all_probs,
        'Score': scores
    })
    output_csv_path = os.path.join(save_dir, "output_results.csv")
    df.to_csv(output_csv_path, index=False)

    print(f"CSV file has been saved to {output_csv_path}")


    auc = roc_auc_score(all_labels, all_probs) 

    output = ('Testing Results: Prec@1 {top1.avg:.3f} Loss {loss.avg:.5f}'
              .format(top1=top1, loss=losses))
    print(output)

    # wandb.log({
    #     "Test Accuracy": top1.avg,
    #     "Test Loss": losses.avg,
    #     "Test AUC":auc})

    if tf_writer is not None:
        tf_writer.add_scalar('loss/test', losses.avg, epoch)
        tf_writer.add_scalar('acc/test_top1', top1.avg, epoch)
        tf_writer.add_scalar('auc/test', auc, epoch)

    return top1.avg,auc

if __name__ == '__main__':
    ct_root = '/database2/clj/ct_hist_files/tumor_vs_normal_resnet_features/pt_files'
    mask_root = '/database2/clj/ct_hist_files/mask_gastric'
    hist_root = '/database2/clj/ct_hist_files/tumor_vs_normal_resnet_features/pt_CTransPath'
    csv_file = '/database2/clj/05-histology_ct_78.5/data.csv'
    split = '/database2/clj/05-histology_ct_78.5/splits/split_1.csv'
    model_path = "/database2/clj/05-histology_ct_78.5/model_best_auc_83.9722.pth"
    save_dir = "/database2/score"
    os.makedirs(save_dir,exist_ok=True)
    
    val_dataset = HistCT(ct_root,hist_root,mask_root, csv_file, split, phase='test')
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config["bs"], shuffle=False, num_workers=8)
    
    full_arch_name = config["arch_name"]

    state_dict = torch.load(model_path)

    model = CTHist()
    model.load_state_dict(torch.load(model_path),strict=False)
    model = model.cuda()
    model.eval()

    criterion = torch.nn.CrossEntropyLoss().cuda()
    tf_writer = SummaryWriter(log_dir=full_arch_name)

    # wandb.watch(model, log="all")
    


        # evaluate on validation set
       
    prec1, auc = validate(val_loader, model, criterion, 0, tf_writer)

            # remember best prec@1 and save checkpoint
    
    
    print(prec1)
    print(auc)

            






