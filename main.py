import os

os.environ['CUDA_VISIBLE_DEVICES'] = '3,6'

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
import logging


# run = wandb.init(project="ct_combine_histology_five_index")
# config = run.config

# hyper-parameters
config = {
         "bs": 1,
         "lr": 5e-4,
         "epoch": 100,
         "alpha": 0.5,
         "accumulate": 16,
         "arch_name": 'K'
        }
logging.basicConfig(filename=r'/database2/clj/05-histology_ct_78.5/K=5.log', level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')


def main(k):
    ct_root = '/database2/clj/ct_hist_files/tumor_vs_normal_resnet_features/pt_files'
    mask_root = '/database2/clj/ct_hist_files/mask_gastric'
    hist_root = '/database2/clj/ct_hist_files/tumor_vs_normal_resnet_features/pt_CTransPath'
    csv_file = '/database2/clj/05-histology_ct_78.5/data.csv'
    split = '/database2/clj/05-histology_ct_78.5/splits/split_%d.csv' % k

    train_dataset = HistCT(ct_root,hist_root,mask_root,csv_file, split, phase='train')
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config["bs"], shuffle=True, num_workers=8)
    test_dataset = HistCT(ct_root,hist_root,mask_root, csv_file, split, phase='test')
    val_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config["bs"], shuffle=False, num_workers=8)

    full_arch_name = config["arch_name"] + '_fold{fold:d}'.format(fold=k)

    if not os.path.exists(full_arch_name):
        os.makedirs(full_arch_name, exist_ok=True)

    model = CTHist()
    model = model.cuda()

    optimizer = torch.optim.SGD(model.parameters(),
                                config["lr"],
                                momentum=0.9,
                                weight_decay=5e-4)
    cudnn.benchmark = True

    # criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5, 1.0])).cuda()
    criterion = torch.nn.CrossEntropyLoss().cuda()

    tf_writer = SummaryWriter(log_dir=full_arch_name)
    # wandb.watch(model, log="all")
    best_prec1 = 0
    best_auc = 0
    for epoch in range(0, config["epoch"]):
        adjust_learning_rate(optimizer, epoch, 'step', [50, config["epoch"]])

        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, tf_writer)

        # evaluate on validation set
        if (epoch + 1) % 1 == 0 or epoch == config["epoch"] - 1:
            prec1,auc = validate(val_loader, model, criterion, epoch, tf_writer)

            # remember best prec@1 and save checkpoint
            is_best = prec1 > best_prec1
            is_best_auc = auc > best_auc
            best_prec1 = max(prec1, best_prec1)
            best_auc = max(auc,best_auc)
            tf_writer.add_scalar('acc/test_top1_best', best_prec1, epoch)

            output_best = 'Best Prec@1: %.3f\t' % (best_prec1)
            output_best_auc = 'Best auc: %.3f\n'%(best_auc)
            logging.info(output_best)
            logging.info(best_auc)
            print(output_best)
            print(output_best_auc)

            if is_best_auc:
                logging.info('Best test AUC, %f' % auc)
                print('Best test AUC, %f' % auc)
                best_auc = max(auc,best_auc)
                model.cpu()
                torch.save(model.state_dict(), os.path.join(full_arch_name, 'model_best_auc.pth'))
                # wandb.save(os.path.join(full_arch_name, 'model_best.pth'))
                model.cuda()
            if is_best:
                logging.info('Best test ACC, %f' % prec1)
                print('Best test ACC, %f' % prec1)
                best_prec1 = max(prec1, best_prec1)
                model.cpu()
                torch.save(model.state_dict(), os.path.join(full_arch_name, 'model_best_acc.pth'))
                # wandb.save(os.path.join(full_arch_name, 'model_best.pth'))
                model.cuda()



def train(train_loader, model, criterion, optimizer, epoch, tf_writer):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    model.train()
    end = time.time()
    for i, (ct, hist,mask, label) in enumerate(train_loader):
        data_time.update(time.time() - end)

        input_ct = torch.autograd.Variable(ct).cuda()
        input_mask = input_mask = torch.autograd.Variable(mask).cuda()
        input_hist = torch.autograd.Variable(hist).cuda()
        
        target = torch.autograd.Variable(label).long().cuda()

        # compute output
        # logits, y_hat, y_prob, attn = model(input_ct, input_hist)
        logits, y_hat, attn,y_prob = model(input_ct, input_hist,input_mask)
        loss = criterion(logits, target)
        
        # measure accuracy and record loss
        prec1 = accuracy(logits.data, target, topk=(1,))
        losses.update(loss.item(), input_ct.size(0))
        top1.update(prec1[0].item(), input_ct.size(0))

        # compute gradient and do SGD step
        loss.backward()

        if i % config["accumulate"] == 0 or (i + 1) == len(train_loader):
            optimizer.step()
            optimizer.zero_grad()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % 40 == 0:
            output = ('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, lr=optimizer.param_groups[-1]['lr']))  # TODO
            logging.info(output)
            print(output)

    # epoch end
    tf_writer.add_scalar('loss/train', losses.avg, epoch)
    tf_writer.add_scalar('acc/train_top1', top1.avg, epoch)
    tf_writer.add_scalar('lr', optimizer.param_groups[-1]['lr'], epoch)


def validate(val_loader, model, criterion, epoch, tf_writer=None):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    # switch to evaluate mode
    model.eval()
    all_labels = []
    all_probs = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0

    end = time.time()
    with torch.no_grad():
        for i, (ct, hist,mask, label) in enumerate(val_loader):
            input_ct = torch.autograd.Variable(ct).cuda()
            input_mask = torch.autograd.Variable(mask).cuda()
            input_hist = torch.autograd.Variable(hist).cuda()
            
            target = torch.autograd.Variable(label).long().cuda()

            # compute output
            logits,attn, y_prob1, y_prob = model(input_ct, input_hist,input_mask)
            loss = criterion(logits, target)

            # measure accuracy and record loss
            prec1 = accuracy(logits.data, target, topk=(1,))
            all_probs.extend(y_prob1.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            _, predicted = torch.max(y_prob.data.cpu(), 1)
            
            true_positives += ((predicted == 1) & (label == 1)).sum().item()
            true_negatives += ((predicted == 0) & (label == 0)).sum().item()
            false_positives += ((predicted == 1) & (label == 0)).sum().item()
            false_negatives += ((predicted == 0) & (label == 1)).sum().item()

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
                logging.info(output)
                print(output)

    auc = roc_auc_score(all_labels, all_probs)
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0 

    sensitivity = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0
    ppv = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    npv = true_negatives / (true_negatives + false_negatives) if (true_negatives + false_negatives) > 0 else 0

    output = ('Testing Results: Prec@1 {top1.avg:.3f} Loss {loss.avg:.5f} precision {precision:5f} recall {recall:5f} f1_score {f1_score:5f}\n'
              .format(top1=top1, loss=losses,precision=precision,recall=recall,f1_score=f1_score ))
    logging.info(output)
    print(output)

    output_index = ('Testing index: sensitivity {sensitivity:.3f} specificity {specificity:.5f} ppv {ppv:5f} npv {npv:5f}'
              .format(sensitivity=sensitivity,specificity=specificity,ppv=ppv,npv=npv ))
    logging.info(output_index)
    print(output_index)
    # wandb.log({
    #     "Test Accuracy": top1.avg,
    #     "Test Loss": losses.avg,
    #     "Test AUC":auc})

    if tf_writer is not None:
        tf_writer.add_scalar('loss/test', losses.avg, epoch)
        tf_writer.add_scalar('acc/test_top1', top1.avg, epoch)
        tf_writer.add_scalar('auc/test', auc, epoch)
        tf_writer.add_scalar('precision/test', precision, epoch)
        tf_writer.add_scalar('recall/test', recall, epoch)
        tf_writer.add_scalar('f1_score/test', f1_score, epoch)

    return top1.avg,auc


def adjust_learning_rate(optimizer, epoch, lr_type, lr_steps):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    if lr_type == 'step':
        decay = 0.1 ** (sum(epoch >= np.array(lr_steps)))
        lr = config["lr"] * decay
        decay = 5e-4
    elif lr_type == 'cos':
        import math
        lr = 0.5 * 2e-3 * (1 + math.cos(math.pi * epoch / config["epoch"]))
        decay = 5e-4
    else:
        raise NotImplementedError
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
        param_group['weight_decay'] = decay


for fold in range(5):
    
    main(fold)

