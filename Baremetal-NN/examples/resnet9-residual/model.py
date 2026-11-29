import torch
import torch.nn as nn
import torch.nn.functional as F

from module_unfixed_woerror import *

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride):
        super(ResidualBlock, self).__init__()
        self.left = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                   padding=padding, stride=stride, bias=False),
            nn.BatchNorm2d(num_features=out_channels, momentum=0.9),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                                   padding=padding, bias=False),
            nn.BatchNorm2d(num_features=out_channels, momentum=0.9)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(num_features=out_channels, momentum=0.9)
            )

    def forward(self, x):
        out = self.left(x)
        out += self.shortcut(x)
        out = F.relu(out)
        
        
        return out



class Net(nn.Module):
    """
    A Residual network.
    """
    def __init__(self):
        super(Net, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv5 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv6 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=4, stride=2, padding=1)
        self.bn6 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv7 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        self.conv8 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(num_features=128, momentum=0.9)
        #self.fc = nn.Linear(in_features=1024, out_features=10, bias=True)
        self.fc = nn.Linear(in_features=2048, out_features=10)


    def forward(self, x):
        # create error vector *3 * qo.scale
        error_vector = torch.randn(128, device=x.device, dtype=torch.float32) * 5
        out = self.conv1(x)
        out = self.bn1(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0571
        out = out + error_vector.view(1, -1, 1, 1) *0.0558
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0206
        out = out + error_vector.view(1, -1, 1, 1) *0.0217
        #out = F.avg_pool2d(out, 2, 2)
        out = F.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0290
        out = out + error_vector.view(1, -1, 1, 1) *0.0305
        out = F.relu(out, inplace=False)
        residual = out
        out = self.conv4(out)
        out = self.bn4(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0256
        out = out + error_vector.view(1, -1, 1, 1) *0.0277
        out = F.relu(out, inplace=False)
        
        out = self.conv5(out)
        out = self.bn5(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0283
        out = out + error_vector.view(1, -1, 1, 1) *0.0315
        out = out + residual
        #out = F.avg_pool2d(out, 2, 2)
        out = F.relu(out)
        out = self.conv6(out)
        out = self.bn6(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0220
        out = out + error_vector.view(1, -1, 1, 1) *0.0234
        #out = F.avg_pool2d(out, 2, 2)
        out = F.relu(out)
        residual = out
        out = self.conv7(out)
        out = self.bn7(out)
        #out = out + error_vector.view(1, -1, 1, 1) *0.0247
        out = out + error_vector.view(1, -1, 1, 1) *0.0265
        out = F.relu(out, inplace=False)
        out = self.conv8(out)
        out = self.bn8(out)    
        #out = out + error_vector.view(1, -1, 1, 1) *0.0234
        out = out + error_vector.view(1, -1, 1, 1) *0.0244
        out = F.relu(out, inplace=False)
        out = out + residual
        #out = F.avg_pool2d(out, 2, 2)
        #out = out.view(-1, out.shape[1] * out.shape[2] * out.shape[3])
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out
    
    def quantize(self, num_bits=4, act_num_bits=6):
        self.qconv1 = QConvBNReLU_first(self.conv1, self.bn1, qi=True, qo=True, num_bits=6, act_num_bits=act_num_bits, img_num_bits=8)
        self.qconv2 = QConvBNReLU(self.conv2, self.bn2, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        #self.qavgpool2d_1 = QAvgPooling2d(kernel_size=2, stride=2, padding=0)
        self.qconv3 = QConvBNReLU(self.conv3, self.bn3, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        self.qconv4 = QConvBNReLU(self.conv4, self.bn4, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        
        #self.qrelu1 = QReLU()
        self.qconv5 = QConvBNReLU(self.conv5, self.bn5, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        self.qadd1 = QAdd(qi1=True, qi2=True, qo=True, num_bits=act_num_bits)
        #self.qavgpool2d_2 = QAvgPooling2d(kernel_size=2, stride=2, padding=0)
        self.qconv6 = QConvBNReLU(self.conv6, self.bn6, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        #self.qavgpool2d_3 = QAvgPooling2d(kernel_size=2, stride=2, padding=0)
        self.qconv7 = QConvBNReLU(self.conv7, self.bn7, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        self.qconv8 = QConvBNReLU(self.conv8, self.bn8, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)
        self.qadd2 = QAdd(qi1=True, qi2=True, qo=True, num_bits=act_num_bits)
        #self.qrelu2 = QReLU()
        #self.qavgpool2d_4 = QAvgPooling2d(kernel_size=2, stride=2, padding=0)
        self.qfc = QLinear(self.fc, qi=True, qo=True, num_bits=num_bits, act_num_bits=act_num_bits)

    def quantize_forward(self, x):
        out = self.qconv1(x)
        out = self.qconv2(out)
        #out = self.qavgpool2d_1(out)
        
        out = self.qconv3(out)
        residual = out
        out = self.qconv4(out)
        
        #out = self.qrelu1(out)
        out = self.qconv5(out)
        out = self.qadd1(out, residual)
        #out = self.qavgpool2d_2(out)
        out = self.qconv6(out)
        #out = self.qavgpool2d_3(out)
        residual = out
        out = self.qconv7(out)
        out = self.qconv8(out)
        out = self.qadd2(out, residual)
        #out = self.qrelu2(out)
        #out = self.qavgpool2d_4(out)
        #out = out.view(-1, out.shape[1] * out.shape[2] * out.shape[3])
        out = torch.flatten(out, 1)
        out = self.qfc(out)
        return out

    def freeze(self):
        self.qconv1.freeze()
        self.qconv2.freeze(qi=self.qconv1.qo)
        #self.qavgpool2d_1.freeze(self.qconv2.qo)
        self.qconv3.freeze(qi=self.qconv2.qo)
        self.qconv4.freeze(qi=self.qconv3.qo)
        #self.qadd1.freeze(qi1=self.qconv4.qo, qi2=self.qconv2.qo)
        #self.qrelu1.freeze(self.qadd1.qo)
        self.qconv5.freeze(qi=self.qconv4.qo)
        self.qadd1.freeze(qi1=self.qconv5.qo, qi2=self.qconv3.qo)
        #self.qavgpool2d_2.freeze(self.qconv5.qo)
        self.qconv6.freeze(qi=self.qadd1.qo)
        #self.qavgpool2d_3.freeze(self.qconv6.qo)
        self.qconv7.freeze(qi=self.qconv6.qo)
        self.qconv8.freeze(qi=self.qconv7.qo)
        self.qadd2.freeze(qi1=self.qconv8.qo, qi2=self.qconv6.qo)
        #self.qrelu2.freeze(self.qadd2.qo)
        #self.qavgpool2d_4.freeze(self.qadd2.qo)
        self.qfc.freeze(qi=self.qadd2.qo)

    def param_fixed_quantization(self):
        w_max = max(self.qconv2.qw.max, self.qconv3.qw.max, self.qconv4.qw.max, self.qconv5.qw.max, self.qconv6.qw.max, self.qconv7.qw.max, self.qconv8.qw.max)
        w_min = min(self.qconv2.qw.min, self.qconv3.qw.min, self.qconv4.qw.min, self.qconv5.qw.min, self.qconv6.qw.min, self.qconv7.qw.min, self.qconv8.qw.min)
        act_max = max(self.qconv1.qo.max, self.qconv2.qo.max, self.qconv3.qo.max, self.qconv4.qo.max, self.qadd1.qo.max, self.qconv5.qo.max, self.qconv6.qo.max, self.qconv7.qo.max, self.qconv8.qo.max, self.qadd2.qo.max)
        act_min = min(self.qconv1.qo.min, self.qconv2.qo.min, self.qconv3.qo.min, self.qconv4.qo.min, self.qadd1.qo.min, self.qconv5.qo.min, self.qconv6.qo.min, self.qconv7.qo.min, self.qconv8.qo.min, self.qadd2.qo.min)
        bias_max = max(self.qconv1.qb.max, self.qconv2.qb.max, self.qconv3.qb.max, self.qconv4.qb.max, self.qconv5.qb.max, self.qconv6.qb.max, self.qconv7.qb.max, self.qconv8.qb.max)
        bias_min = min(self.qconv1.qb.min, self.qconv2.qb.min, self.qconv3.qb.min, self.qconv4.qb.min, self.qconv5.qb.min, self.qconv6.qb.min, self.qconv7.qb.min, self.qconv8.qb.min)
        #print('\nconv1_w_max= {:.4f} conv2_w_max= {:.4f} conv3_w_max= {:.4f} conv4_w_max= {:.4f} conv5_w_max= {:.4f} conv6_w_max= {:.4f} conv7_w_max= {:.4f} conv8_w_max= {:.4f} fc_w_max= {:.4f} '.format(self.qconv1.qw.max, self.qconv2.qw.max, self.qconv3.qw.max, self.qconv4.qw.max, self.qconv5.qw.max, self.qconv6.qw.max, self.qconv7.qw.max, self.qconv8.qw.max, self.qfc.qw.max))
        #print('\nconv1_w_min= {:.4f} conv2_w_min= {:.4f} conv3_w_min= {:.4f} conv4_w_min= {:.4f} conv5_w_min= {:.4f} conv6_w_min= {:.4f} conv7_w_min= {:.4f} conv8_w_min= {:.4f} fc_w_min= {:.4f} '.format(self.qconv1.qw.min, self.qconv2.qw.min, self.qconv3.qw.min, self.qconv4.qw.min, self.qconv5.qw.min, self.qconv6.qw.min, self.qconv7.qw.min, self.qconv8.qw.min, self.qfc.qw.min))
        #print('\nconv1_actin_max= {:.4f} conv1_actout_max= {:.4f} conv2_actout_max= {:.4f} conv3_actout_max= {:.4f} conv4_actout_max= {:.4f} add1_actout_max= {:.4f} conv5_actout_max= {:.4f} conv6_actout_max= {:.4f} conv7_actout_max= {:.4f} conv8_actout_max= {:.4f} add2_actout_max= {:.4f} '.format(self.qconv1.qi.max, self.qconv1.qo.max,self.qconv2.qo.max, self.qconv3.qo.max, self.qconv4.qo.max, self.qadd1.qo.max, self.qconv5.qo.max, self.qconv6.qo.max, self.qconv7.qo.max, self.qconv8.qo.max, self.qadd2.qo.max))
        #print('\nconv1_actin_min= {:.4f} conv1_actout_min= {:.4f} conv2_actout_min= {:.4f} conv3_actout_min= {:.4f} conv4_actout_min= {:.4f} add1_actout_min= {:.4f} conv5_actout_min= {:.4f} conv6_actout_min= {:.4f} conv7_actout_min= {:.4f} conv8_actout_min= {:.4f} add2_actout_min= {:.4f} '.format(self.qconv1.qi.min, self.qconv1.qo.min,self.qconv2.qo.min, self.qconv3.qo.min, self.qconv4.qo.min, self.qadd1.qo.min, self.qconv5.qo.min, self.qconv6.qo.min, self.qconv7.qo.min, self.qconv8.qo.min, self.qadd2.qo.min))
        
        return w_max, w_min, act_max, act_min, bias_max, bias_min
    
    def freeze_fixed_quantization(self, w_scale, w_zero_point, act_scale, act_zero_point, bias_scale, bias_zero_point):
        self.qconv1.freeze(w_scale=self.qconv1.qw.scale, w_zero_point=self.qconv1.qw.zero_point, actin_scale=self.qconv1.qi.scale, actin_zero_point=self.qconv1.qi.zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        self.qconv2.freeze(qi=self.qconv1.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        #self.qavgpool2d_1.freeze(self.qconv2.qo)
        self.qconv3.freeze(qi=self.qconv2.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        self.qconv4.freeze(qi=self.qconv3.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        #self.qadd1.freeze(qi1=self.qconv4.qo, qi2=self.qconv2.qo, act_scale=act_scale, act_zero_point=act_zero_point)
        #self.qrelu1.freeze(self.qadd1.qo)
        self.qconv5.freeze(qi=self.qconv4.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        self.qadd1.freeze(qi1=self.qconv5.qo, qi2=self.qconv3.qo, act_scale=act_scale, act_zero_point=act_zero_point)
        #self.qavgpool2d_2.freeze(self.qconv5.qo)
        self.qconv6.freeze(qi=self.qadd1.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        #self.qavgpool2d_3.freeze(self.qconv6.qo)
        self.qconv7.freeze(qi=self.qconv6.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        self.qconv8.freeze(qi=self.qconv7.qo, w_scale=w_scale, w_zero_point=w_zero_point, actin_scale=act_scale, actin_zero_point=act_zero_point, actout_scale=act_scale, actout_zero_point=act_zero_point, bias_scale=bias_scale, bias_zero_point=bias_zero_point)
        self.qadd2.freeze(qi1=self.qconv8.qo, qi2=self.qconv6.qo, act_scale=act_scale, act_zero_point=act_zero_point)
        #self.qrelu2.freeze(self.qadd2.qo)
        #self.qavgpool2d_4.freeze(self.qadd2.qo)
        self.qfc.freeze(qi=self.qadd2.qo, w_scale=self.qfc.qw.scale, w_zero_point=self.qfc.qw.zero_point, act_scale=act_scale, act_zero_point=act_zero_point, bias_scale=self.qfc.qb.scale, bias_zero_point=self.qfc.qb.zero_point)

    def fixed_quantize_forward(self, x):
        out = self.qconv1.fixed_forward(x)
        out = self.qconv2.fixed_forward(out)
        #out = self.qavgpool2d_1(out)
        
        out = self.qconv3.fixed_forward(out)
        residual = out
        out = self.qconv4.fixed_forward(out)
        
        #out = self.qrelu1(out)
        out = self.qconv5.fixed_forward(out)
        out = self.qadd1.fixed_forward(out, residual)
        #out = self.qavgpool2d_2(out)
        out = self.qconv6.fixed_forward(out)
        #out = self.qavgpool2d_3(out)
        residual = out
        out = self.qconv7.fixed_forward(out)
        out = self.qconv8.fixed_forward(out)
        out = self.qadd2.fixed_forward(out, residual)
        #out = self.qrelu2(out)
        #out = self.qavgpool2d_4(out)
        #out = out.view(-1, out.shape[1] * out.shape[2] * out.shape[3])
        out = torch.flatten(out, 1)
        out = self.qfc.fixed_forward(out)
        return out

    def quantize_inference(self, x, error_vector=None, hist=None):

        #random_indices = torch.randint(0, 3, (128,), dtype=torch.long, device=x.device)
        #error_vector = (random_indices-1).float()
        #print('random vector for modeling hardware error:', error_vector)
        #error_vector = None
        #print("input: ", x[:,:,3:7,3:7])
        qx = quantize_tensor(x, scale=self.qconv1.qi.scale, zero_point=self.qconv1.qi.zero_point, num_bits=8)
        #print("quantized input: ", qx[:,:,3:7,3:7])
        '''vals = qx.flatten()
        #print('qx: {:.1f}'.format(vals))
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=256)  # length-256 histogram
        if hist is not None:
            # ensure same device and dtype for accumulation
            if hist.device != counts.device:
                counts = counts.to(hist.device)
            hist += counts.to(hist.dtype)
        else:
            print("qx for conv2 histogram 0..255:", counts.tolist())'''
        print('conv1:w_scale: {:.6f}, w_zero_point: {:.6f}, image_scale: {:.6f}, image_zero_point: {:.6f}'.format(self.qconv1.qw.scale, self.qconv1.qw.zero_point, self.qconv1.qi.scale, self.qconv1.qi.zero_point))
        #qx = self.qconv1.qi.quantize_tensor(x)
        qx = self.qconv1.quantize_inference(qx, error_vector=error_vector)
        print('w_scale: {:.6f}, w_zero_point: {:.6f}, act_scale: {:.6f}, act_zero_point: {:.6f}, bias_scale: {:.6f}, bias_zero_point: {:.6f}'.format(self.qconv2.qw.scale, self.qconv2.qw.zero_point, self.qconv2.qi.scale, self.qconv2.qi.zero_point, self.qconv2.qb.scale, self.qconv2.qb.zero_point))
        
        qx = self.qconv2.quantize_inference(qx, error_vector=error_vector, computing_layer=2)
        #qx = self.qavgpool2d_1.quantize_inference(qx)
        #residual = qx
        #return qx
        qx = self.qconv3.quantize_inference(qx, error_vector=error_vector, computing_layer=3)
        residual = qx
        
        qx = self.qconv4.quantize_inference(qx, error_vector=error_vector, computing_layer=4)
        
        #qx = self.qrelu1.quantize_inference(qx)
        qx = self.qconv5.quantize_inference(qx, error_vector=error_vector, computing_layer=5)
        
        qx = self.qadd1.quantize_inference(qx, residual)
        
        #qx = self.qavgpool2d_2.quantize_inference(qx)
        qx = self.qconv6.quantize_inference(qx, error_vector=error_vector, computing_layer=6)
        #qx = self.qavgpool2d_3.quantize_inference(qx)
        residual = qx
        
        qx = self.qconv7.quantize_inference(qx, error_vector=error_vector, computing_layer=7)
        
        
        
        qx = self.qconv8.quantize_inference(qx, error_vector=error_vector, computing_layer=8)
        qx = self.qadd2.quantize_inference(qx, residual)
        
        #qx = self.qrelu2.quantize_inference(qx)
        #qx = self.qavgpool2d_4.quantize_inference(qx)
        
        #qx = qx.view(-1, qx.shape[1] * qx.shape[2] * qx.shape[3])
        qx = torch.flatten(qx, 1)

        qx = self.qfc.quantize_inference(qx, error_vector=error_vector)
        
        out = self.qfc.qo.dequantize_tensor(qx)
        return out
