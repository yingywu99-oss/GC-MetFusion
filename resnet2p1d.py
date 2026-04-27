import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_inplanes():
    return [64, 128, 256, 512]


def conv1x3x3(in_planes, mid_planes, stride=1):
    return nn.Conv3d(in_planes,
                     mid_planes,
                     kernel_size=(1, 3, 3),
                     stride=(1, stride, stride),
                     padding=(0, 1, 1),
                     bias=False)


def conv3x1x1(mid_planes, planes, stride=1):
    return nn.Conv3d(mid_planes,
                     planes,
                     kernel_size=(3, 1, 1),
                     stride=(stride, 1, 1),
                     padding=(1, 0, 0),
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        n_3d_parameters1 = in_planes * planes * 3 * 3 * 3
        n_2p1d_parameters1 = in_planes * 3 * 3 + 3 * planes
        mid_planes1 = n_3d_parameters1 // n_2p1d_parameters1
        self.conv1_s = conv1x3x3(in_planes, mid_planes1, stride)
        self.bn1_s = nn.BatchNorm3d(mid_planes1)
        self.conv1_t = conv3x1x1(mid_planes1, planes, stride)
        self.bn1_t = nn.BatchNorm3d(planes)

        n_3d_parameters2 = planes * planes * 3 * 3 * 3
        n_2p1d_parameters2 = planes * 3 * 3 + 3 * planes
        mid_planes2 = n_3d_parameters2 // n_2p1d_parameters2
        self.conv2_s = conv1x3x3(planes, mid_planes2)
        self.bn2_s = nn.BatchNorm3d(mid_planes2)
        self.conv2_t = conv3x1x1(mid_planes2, planes)
        self.bn2_t = nn.BatchNorm3d(planes)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1_s(x)
        out = self.bn1_s(out)
        out = self.relu(out)
        out = self.conv1_t(out)
        out = self.bn1_t(out)
        out = self.relu(out)

        out = self.conv2_s(out)
        out = self.bn2_s(out)
        out = self.relu(out)
        out = self.conv2_t(out)
        out = self.bn2_t(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)

        n_3d_parameters = planes * planes * 3 * 3 * 3
        n_2p1d_parameters = planes * 3 * 3 + 3 * planes
        mid_planes = n_3d_parameters // n_2p1d_parameters
        self.conv2_s = conv1x3x3(planes, mid_planes, stride)
        self.bn2_s = nn.BatchNorm3d(mid_planes)
        self.conv2_t = conv3x1x1(mid_planes, planes, stride)
        self.bn2_t = nn.BatchNorm3d(planes)

        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2_s(out)
        out = self.bn2_s(out)
        out = self.relu(out)
        out = self.conv2_t(out)
        out = self.bn2_t(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 n_input_channels=3,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 n_classes=400):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        n_3d_parameters = 3 * self.in_planes * conv1_t_size * 7 * 7
        n_2p1d_parameters = 3 * 7 * 7 + conv1_t_size * self.in_planes
        mid_planes = n_3d_parameters // n_2p1d_parameters
        self.conv1_s = nn.Conv3d(n_input_channels,
                                 mid_planes,
                                 kernel_size=(1, 7, 7),
                                 stride=(1, 2, 2),
                                 padding=(0, 3, 3),
                                 bias=False)
        self.bn1_s = nn.BatchNorm3d(mid_planes)
        self.conv1_t = nn.Conv3d(mid_planes,
                                 self.in_planes,
                                 kernel_size=(conv1_t_size, 1, 1),
                                 stride=(conv1_t_stride, 1, 1),
                                 padding=(conv1_t_size // 2, 0, 0),
                                 bias=False)
        self.bn1_t = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, block_inplanes[0], layers[0],
                                       shortcut_type)
        self.layer2 = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3 = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4 = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool1 = nn.AdaptiveAvgPool3d((32, 1, 1))
        self.avgpool2 = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(block_inplanes[3] * block.expansion, n_classes)
        self.iaff2 = iAFF3D(channels=128)
        self.iaff3 = iAFF3D(channels=256)
        self.iaff4 = iAFF3D(channels=512)
        self.fused_combiner = FusedFeatureCombiner(num_features = [128, 256, 512], out_features = 512)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()

        out = torch.cat([out.data, zero_pads], dim=1)

        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(
            block(in_planes=self.in_planes,
                  planes=planes,
                  stride=stride,
                  downsample=downsample))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x, mask,return_f=False):
       
        # x = self.conv1_s(x)
        # x = self.bn1_s(x)
        # x = self.relu(x)
        # x = self.conv1_t(x)
        # x = self.bn1_t(x)
        # x = self.relu(x)

        # if not self.no_max_pool:
        #     x = self.maxpool(x)

        # x = self.layer1(x)
        # x = self.layer2(x)
        # x = self.layer3(x)
        # x = self.layer4(x)

        # x = self.avgpool(x)

        # x = x.view(x.size(0), -1)
        # if return_f:
        #     return x
        # x = self.fc(x)

        # return x
         #1x3x512x512xN
        self.seq1 = nn.Sequential(
            self.conv1_s,
            self.bn1_s,
            self.relu,
            self.conv1_t,
            self.bn1_t,
            self.relu,
            
        )

    
        

        # self.seq2 = nn.Sequential(
            
        #     self.layer1,
        #     self.layer2,
        #     self.layer3,            
        #     self.layer4,
        # ).to("cuda:1")
        # x = x.cuda(1)
        # x = self.seq1(x)
        # x= x.cuda(0)
        # print(x.shape)  #1x64x512x512/2xN/2
        # x = self.layer1(x)
        # print(x.shape)  #1x64x512x512/2xN/2
        # x = self.layer2(x)
        # print(x.shape) #1x128x512/2x512/4xN/4
        # x = self.layer3(x)
        # print(x.shape)  #1x256x512/4x512/8xN/8
        # x = self.layer4(x)
        # print(x.shape)
        self.layer1 = self.layer1.to("cuda:1")
        self.layer2 = self.layer2.to("cuda:1")
        self.layer3 = self.layer3.to("cuda:1")
        self.layer4 = self.layer4.to("cuda:1")

        mask += 1e-6
        maskx = x * mask
       
        x = self.seq1(x)
        
        maskx = self.seq1(maskx)
        
        if not self.no_max_pool:
            x = self.maxpool(x)
            maskx = self.maxpool(maskx)

       
        x = x.cuda(1)
        maskx = maskx.cuda(1)
        
        x = self.layer1(x)
        maskx = self.layer1(maskx)
        xlayer2 = self.layer2(x)
        maskxlayer2 = self.layer2(maskx)
        
        iaff_layer2 = self.iaff2(xlayer2, maskxlayer2)

        xlayer3 = self.layer3(xlayer2)
        maskxlayer3 = self.layer3(maskxlayer2)
        iaff_layer3 = self.iaff3(xlayer3,maskxlayer3)

        xlayer4 = self.layer4(xlayer3)
        maskxlayer4 = self.layer4(maskxlayer3)

        self.iaff2 = self.iaff2.to("cuda:1")
        self.iaff3 = self.iaff3.to("cuda:1")
        self.iaff4 = self.iaff4.to("cuda:1")

        iaff_layer2 = self.iaff2(xlayer2, maskxlayer2).cuda(0)
        iaff_layer3 = self.iaff3(xlayer3,maskxlayer3).cuda(0)
        iaff_layer4 = self.iaff4(xlayer4,maskxlayer4).cuda(0)

        fused_feature = self.fused_combiner([iaff_layer2, iaff_layer3, iaff_layer4])

        out = fused_feature
        out  =self.avgpool2(out)
        out =out.view(out.size(0),-1)

        # x = x.cuda(0)


        # x1 = self.avgpool1(x)
        # x1 = x1.squeeze()
        # x1 = x1.transpose(0, 1)
        # # x = x.view(x.size(0), -1)
        # x2 = self.avgpool2(x)
        # x2 = x2.view(x2.size(0), -1)
       
        if return_f:
            return out
        x = self.fc(x)

        return out
    

class iAFF3D(nn.Module):

    def __init__(self, channels, r=4):
        super(iAFF3D, self).__init__()
        inter_channels = int(channels // r)
        self.soft_pool = SoftPool3d()

        self.local_att = nn.Sequential(
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(channels),
        )

        self.global_att = nn.Sequential(
            self.soft_pool,
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(channels),
        )

        self.local_att2 = nn.Sequential(
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(channels),
        )

        self.global_att2 = nn.Sequential(
            self.soft_pool,
            nn.Conv3d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            ConditionalBatchNorm3d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)
        xi = x * wei + residual * (1 - wei)

        xl2 = self.local_att2(xi)
        xg2 = self.global_att2(xi)
        xlg2 = xl2 + xg2
        wei2 = self.sigmoid(xlg2)
        xo = x * wei2 + residual * (1 - wei2)
        return xo

class SoftPool3d(nn.Module):
    def __init__(self, output_size=(1, 1, 1)):
        super(SoftPool3d, self).__init__()
        self.output_size = output_size

    def forward(self, x):
        x = soft_pool3d(x, kernel_size=1, stride=2)
        x = F.adaptive_avg_pool3d(x, self.output_size)
        return x

def soft_pool3d(x, kernel_size=2, stride=None, force_inplace=False):
    if stride is None:
        stride = _triple(kernel_size)
    kernel_size = _triple(kernel_size)
    
    max_val = x.max(dim=1, keepdim=True)[0]
    x_exp = torch.exp(x - max_val)
    e_x = torch.sum(x_exp, dim=1, keepdim=True)
    
    pooled_x = F.avg_pool3d(x_exp * x, kernel_size, stride=stride).mul_(sum(kernel_size))
    pooled_ex = F.avg_pool3d(e_x, kernel_size, stride=stride).mul_(sum(kernel_size))

    safe_pooled_ex = pooled_ex + 1e-8
    
    return pooled_x.div_(safe_pooled_ex)

def _triple(x):
    if isinstance(x, int):
        return (x, x, x)
    return x

class ConditionalBatchNorm3d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super(ConditionalBatchNorm3d, self).__init__()
        self.batch_norm = nn.BatchNorm3d(num_features, eps, momentum, affine, track_running_stats)
        self.track_running_stats = track_running_stats

    def forward(self, x):
        if x.size(0) > 1 or not self.track_running_stats:
            return self.batch_norm(x)
        else:
            return x
        

class FusedFeatureCombiner(nn.Module):
    def __init__(self, num_features, out_features):
        super(FusedFeatureCombiner, self).__init__()
        self.num_features = num_features
        self.out_features = out_features
        self.conv1x1x1_list = nn.ModuleList([nn.Conv3d(nf, out_features, kernel_size=1) for nf in num_features])

    def forward(self, feature_list):
        adjusted_features = []
        target_size = feature_list[0].size()[2:]
        for feature, conv in zip(feature_list, self.conv1x1x1_list):
            resized_feature = F.interpolate(feature, size=target_size, mode='trilinear', align_corners=False)
            adjusted_feature = conv(resized_feature)
            adjusted_features.append(adjusted_feature)
        fused_feature = torch.sum(torch.stack(adjusted_features), dim=0) / len(adjusted_features)
        
        return fused_feature
        


def generate_model(model_depth, **kwargs):
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]

    if model_depth == 10:
        model = ResNet(BasicBlock, [1, 1, 1, 1], get_inplanes(), **kwargs)
    elif model_depth == 18:
        model = ResNet(BasicBlock, [2, 2, 2, 2], get_inplanes(), **kwargs)
    elif model_depth == 34:
        model = ResNet(BasicBlock, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 50:
        model = ResNet(Bottleneck, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 101:
        model = ResNet(Bottleneck, [3, 4, 23, 3], get_inplanes(), **kwargs)
    elif model_depth == 152:
        model = ResNet(Bottleneck, [3, 8, 36, 3], get_inplanes(), **kwargs)
    elif model_depth == 200:
        model = ResNet(Bottleneck, [3, 24, 36, 3], get_inplanes(), **kwargs)

    return model
