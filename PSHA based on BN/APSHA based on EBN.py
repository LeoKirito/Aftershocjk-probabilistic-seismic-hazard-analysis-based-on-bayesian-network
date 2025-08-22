# -*- coding: utf-8 -*-
"""
Modified on  2 5 2023

@author: Kirito
此程序用来构建BN_RISKALL Chapter2 general omori 的BN    实际上 modified omori
衰减关系采用椭圆方程
M的抽样采用截断GR分布
"""
import neticapy as ne
import inspect
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import time as ti
import pandas as pd
from scipy.io import loadmat
import scipy.io as scio
import re

def Mas_CPT(Mms_prob,Mms2Mas_rate):
    '''
    此函数用来生成给出主震震级概率分布的余震边缘概率分布，见BN_RISKALL.docx Chapter2.3,以及data.xlsx sheet'APSHA'
    Parameters
    ----------
    Mms_prob:主震震级概率分布，即Mms节点的边缘分布
    Mms2Mas_rate:主震引起余震的区间rate分布，注意不是exceedance_rate，如果是三维，第三个维度表示时间
    参考CPT_calculation.xlsx以及data.xlsx
    Returns
    -------
    Mas_prob   余震震级概率的边缘分布,每年应该是一样的  ，8*n
    as_rate   余震的总rate,每年一个数，一维向量
    '''
    if Mms2Mas_rate.ndim == 2:
        n,m = Mms2Mas_rate.shape   
        Mms2Mas_rate = Mms2Mas_rate.reshape(n,m,1)  # 将二维扩展到三维
    Mms_prob = np.array(Mms_prob).reshape(len(Mms_prob),1)   #将Mms_prob 转成np
    dim =  Mms2Mas_rate.shape  #存放三维长度   
    Mas_prob = np.zeros((dim[0],dim[2]))   #生成Mas_prob的0矩阵，每年是个向量
    as_rate = np.zeros((dim[2]))    # 生成as_rate的0矩阵   每年就是一个总rate
    cal_rate = np.zeros(dim)   #计算用的矩阵，用Mms_prob乘对应的Mms2Mas_rate得到，参考 data.xlsx sheet'APSHA',23-30行
    cal_sum = np.zeros((dim[0],dim[2]))   #存放每年余震的各震级档rate，参考 data.xlsx sheet'APSHA', 31行
    for i in range(dim[2]):   # 对每年来说：
        cal_rate[:,:,i] = Mms_prob * Mms2Mas_rate[:,:,i]
        cal_sum[:,i] = np.sum(cal_rate[:,:,i],axis=0)
        as_rate[i] = np.sum(cal_sum[:,i])
        Mas_prob[:,i] = cal_sum[:,i]/as_rate[i]
        
    return Mas_prob,as_rate

def define_dbn_node(groups, net=None):
    '''
     # 使用字典来批量定义dbn的节点（或者是批量定义变量）
    Parameters
    ----------
    groups : 字典，每个键值对表示前缀和该前缀的变量数
    net : 需要定义的网络，如果没有的话就是只批量定义变量
    Returns
    -------
    variables : 包含全部结果的字典
    '''
    variables = {}

    # 遍历每组变量
    if net is None:
        
        for group_prefix, number_of_variables in groups.items():
        # 使用循环创建每组变量
            for i in range(1, number_of_variables + 1):
                variables[f"{group_prefix}{i}"] = None
    else:  
        for group_prefix, number_of_variables in groups.items():
            # 使用循环创建每组变量
            for i in range(1, number_of_variables + 1):
                variables[f"{group_prefix}{i}"] = net.get_node_named(f"{group_prefix}{i}")

    return variables

def create_repeated_rows_array(arr, n):
    """
    在给定数组的基础上，将每一行重复 n 次并按顺序垂直堆叠。
    ----------
    arr : numpy.ndarray 输入数组，其每一行将被重复 n 次。
    n : int 每行需要重复的次数。
    -------
    numpy.ndarray 新构建的数组，其中每一行都重复了 n 次。
    """
    result = []

    for row in arr:
        repeated_rows = np.tile(row, (n, 1))
        result.append(repeated_rows)

    return np.vstack(result)

abspath = os.getcwd()  # 获取当前路径
rootpath = os.path.abspath('..')  # 获取上级路径

env = ne.Environ('***')  # 输入netica密钥
filepath = abspath+'/nefile/PSHA_chapter2.3_IM_AUxian_ellipse_modified_omori.neta'
PSHA_BN2_3 = ne.Net('PSHA_BN2_3',file=filepath,options='NO_VISUAL_INFO')
nodes_PSHA_BN2_3 = PSHA_BN2_3.nodes
# 读取节点
Site = PSHA_BN2_3.get_node_named('Site')
Seismic_zone = PSHA_BN2_3.get_node_named('Seismic_zone')
Source = PSHA_BN2_3.get_node_named('Source')
MS_rate = PSHA_BN2_3.get_node_named('MS_rate')
Distance = PSHA_BN2_3.get_node_named('R')
EpsilonMS = PSHA_BN2_3.get_node_named('EpsilonMS')
EpsilonAS = PSHA_BN2_3.get_node_named('EpsilonAS')
Delta = PSHA_BN2_3.get_node_named('Delta')
Phi = PSHA_BN2_3.get_node_named('Phi')
Theta = PSHA_BN2_3.get_node_named('Theta')

Mms = PSHA_BN2_3.get_node_named('Mms')
IMms = PSHA_BN2_3.get_node_named('IMms')

Mas_condition = PSHA_BN2_3.get_node_named('Mas_condition')
Mas_uncondition = PSHA_BN2_3.get_node_named('Mas_uncondition')
AS_rate_condition = PSHA_BN2_3.get_node_named('AS_rate_condition')
AS_rate_unconditon = PSHA_BN2_3.get_node_named('AS_rate_uncondition')
IMas_condition = PSHA_BN2_3.get_node_named('IMas_condition')
IMas_uncondition = PSHA_BN2_3.get_node_named('IMas_uncondition')

node_t = PSHA_BN2_3.get_node_named('t')


#%% 处理原BN，添加CPT等
# 添加CPT
rate = 1.3445246757
# 时间t
t_total = len(node_t.state_numbers) #总时间，在这里改需要用add_states，比较繁琐，直接定义算了
# Source to Seismic_zone的条件概率
Seismic_zone_CPT = [0.59871308, 0.04615888, 0.141345923, 0.03987375, 0.173908366]  
Seismic_zone.set_CPT('Target_site',Seismic_zone_CPT)
# Seismic_zone to Source 的条件概率  依次是ABCDE地震带到各source的概率
Source_CPTA = [0.0539, 0.051, 0.0611, 0.0517, 0.053, 0.0222, 0.0316, 0.0456, 0.051, 
               0.086, 0.0738, 0.0644, 0.051, 0.1008, 0.0577, 0.1094, 0.0358]
Source_CPTA = Source_CPTA + [0] * (30 - len(Source_CPTA))  # 补到30位
Source_CPTB = [0] * 17 + [1] + [0] * 12   
Source_CPTC = [0] * 18 + [0.5777, 0.4223] + [0] * 10
Source_CPTD = [0] * 20 + [0.3896, 0.3052, 0.3052] + [0] * 7
Source_CPTE = [0] * 23 + [0.15656, 0.13917, 0.19881, 0.16108, 0.09387, 0.15299, 0.09752]
Source.set_CPT(None,Source_CPTA + Source_CPTB + Source_CPTC + Source_CPTD +Source_CPTE) 
# Source to Magnitude 的条件概率
df = pd.read_excel(abspath+'/CPT_calculation.xlsx', skiprows=3, index_col=0,sheet_name='Source2M')  # 从表格里读取数据
Mms_CPT = df.values.flatten()  #改写成一维数组
Mms.set_CPT(None,Mms_CPT)
# Source to Distance 的条件概率
Distance.intervals = np.arange(0, 401, 20).tolist()   #  为Distance手动输入分档
df = pd.read_excel(abspath+'/CPT_calculation.xlsx',nrows=30, skiprows=3, index_col=0,sheet_name='Source2R')  # 从表格里读取数据
Distance_CPT = df.values.flatten()  #改写成一维数组
Distance.set_CPT(None,Distance_CPT)
# Source & R to Phi 的条件概率
Phi.intervals = np.arange(0, 361, 20).tolist()   #  为Phi动输入分档,已在netica中输入
df = loadmat(abspath+'\Phi_prob.mat')['Phi_prob']
for i in range(df.shape[0]):
    for j in range(df.shape[1]):
        if sum(df[i,j,:]) != 1:
            df[i,j,-1] = 1 - sum(df[i,j,:-1])
Phi_CPT = df.flatten()
Phi.set_CPT(None,Phi_CPT)
# Source to Delta的条件概率
df = pd.read_excel(abspath+'/CPT_calculation.xlsx',nrows=30, skiprows=3, index_col=0,sheet_name='Source2Delta')  # 从表格里读取数据
Delta_CPT = df.values.flatten()  #改写成一维数组
Delta.set_CPT(None,Delta_CPT)
# Phi,Delta到Theta的概率
Theta.intervals = np.arange(0, 361, 20).tolist()
Theta.equation = 'Theta (Phi, Delta) = (Phi - Delta -180)>0? Phi-Delta-180:180+Phi-Delta'
Theta.equation_to_table(100, 0, 0)
# EpsilonMS 的概率
EpsilonMS.intervals = np.round(np.arange(-2.5,2.51,0.2),2).tolist()  # 用round是为了避免出现0.999999999999996这种情况
EpsilonMS.equation = 'P (EpsilonMS | ) = NormalDist(EpsilonMS,0,1)'
EpsilonMS.equation_to_table(100, 0, 0)

# M,R,Theta,ε  to  IMms 的概率  此处采用的是椭圆方程 
IMms_interval = np.concatenate((np.linspace(0, 0.08,5), np.linspace(0.1, 1.2, 12)))  #[0,0.02,0.04...0.1,0.2,0.3...1.2]
IMms_interval = np.insert(IMms_interval,1,0.01)   #IM的分布
IMms.intervals = IMms_interval
IMms_prob = np.load('IM_prob_ellipse_GR.npy')
IMms_CPT = IMms_prob.flatten()
IMms.set_CPT(None, IMms_CPT)

#%%  半手动构建余震BN
###  -----以上完成了主震的BN，下面要半手动构建余震BN -----###  最早的时候，余震所有节点都是在程序里添加的，这里使用的nefile里已经添加了
#  condition和uncondition的节点，Mas,evidence的节点需要后续手动添加
# 构建表征未知主震信息时的余震震级与IM分布，见BN_RISKALL 2.3
# 读取matlab事先算好的Mms2Mas.mat，包含interval_rate, interval_prob,sum_rate,exceedance_rate
path = abspath + '/Mms2Mas.mat'    
Mms2Mas_mat = scio.loadmat(path)

# EpsilonAS 的概率
EpsilonAS.intervals = np.round(np.arange(-2.5,2.51,0.2),2).tolist()  # 用round是为了避免出现0.999999999999996这种情况
EpsilonAS.equation = 'P (EpsilonAS | ) = NormalDist(EpsilonAS,0,1)'
EpsilonAS.equation_to_table(100, 0, 0)

# Mms to Mas_condition
Mas_condition_CPT = Mms2Mas_mat['interval_prob'][:,:,0].flatten()  # 其实50年每年都是一样的
Mas_condition.set_CPT(None,Mas_condition_CPT)

# AS_rate_condition  #需展开后再根据t填入,它是Mms2Mas_mat里的sum_rate

# Mms to Mas_uncondition
# 需要主震震级的边缘分布，但是由于本nefile需要展开后才能compile才能获得主震震级边缘分布，此时再按时间添加Mms2Mas_contion有些麻烦
# 所以这里采用PSHA_BN1_6_ellipse_GR_py里预算算好的主震震级边缘分布，和此处应该是一样的

Mms_prob = np.load('Mms_prob.npy')

Mms2Mas_rate = Mms2Mas_mat['interval_rate']    # 50年的Mms to Mas 的rate  是个8*8*50的数组
# 下面计算Mas_uncontion的 CPT，是8*50，50列应该是一样，对应每年Mas_uncondition的边缘分布；
# 和 AS_rate_uncondition的值，后者是1*50,对应每年的uncondition的总AS_rate_uncondition
# 于Mas_uncondition事实上不随着时间变化，所以取消了从AS_rate_uncondition到Mas_uncondition的连结
# 这样可以避免Mas_uncondition和IMas_uncondition随时间展开从而浪费计算资源
Mas_uncondition_CPT,AS_rate_uncondition_value = Mas_CPT(Mms_prob,Mms2Mas_rate)  

Mas_uncondition_CPT = Mas_uncondition_CPT[:,0]
Mas_uncondition.set_CPT(None,Mas_uncondition_CPT)

# AS_rate_uncondition  #需展开后再根据t填入

# Mas_condition,R,Theta,ε  to  IMas_condition 的概率  此处采用的是椭圆方程 
IMas_condition_interval = np.concatenate((np.linspace(0, 0.08,5), np.linspace(0.1, 1.2, 12)))  #[0,0.02,0.04...0.1,0.2,0.3...1.2]
IMas_condition_interval = np.insert(IMas_condition_interval,1,0.01)   #IM的分布
IMas_condition.intervals = IMas_condition_interval
IMas_condition.set_CPT(None, IMms_CPT)     # 对于IMms,IMas_conditon,IMas_unconditon,IMas_evidence来说他们的CPT都是一样的

# Mas_uncondition,R,Theta,ε  to  IMas_uncondition 的概率  此处采用的是椭圆方程 
IMas_uncondition_interval = np.concatenate((np.linspace(0, 0.08,5), np.linspace(0.1, 1.2, 12)))  #[0,0.02,0.04...0.1,0.2,0.3...1.2]
IMas_uncondition_interval = np.insert(IMas_uncondition_interval,1,0.01)   #IM的分布
IMas_uncondition.intervals = IMas_uncondition_interval
IMas_uncondition.set_CPT(None, IMms_CPT)     # 对于IMms,IMas_conditon,IMas_unconditon,IMas_evidence来说他们的CPT都是一样的


#%%  展开网络
# 
step_num = 49  #增加展开的数量，加上原始的共有step_num+1个节点
DBN_PSHA_BN2_3 = PSHA_BN2_3.expand_time_series(result_time=49, burn_time=1) #展开DBN  burn_time表示从DBN第一个节点的编号
nodes_DBN_PSHA_BN2_3 = DBN_PSHA_BN2_3.nodes.nodes

for node in nodes_DBN_PSHA_BN2_3:
    node.equation_to_table(100,False,False)


#%% ########## 手动为部分节点添加取值、概率  并compile #########


groups = {'t':step_num+1}    #定义前缀和数量
nodes_t = define_dbn_node(groups,DBN_PSHA_BN2_3)
groups = {'AS_rate_condition':step_num+1}    #定义前缀和数量
nodes_AS_rate_condition = define_dbn_node(groups,DBN_PSHA_BN2_3)
groups = {'AS_rate_uncondition':step_num+1}    #定义前缀和数量
nodes_AS_rate_uncondition = define_dbn_node(groups,DBN_PSHA_BN2_3)

# t_total = len(nodes_t['t1'].get_beliefs())   # 总年数，这样需要点计算量，直接在前文根据情况定义了
AS_rate_condition_CPT = create_repeated_rows_array(np.eye(8),t_total)
AS_rate_condition_CPT = AS_rate_condition_CPT.flatten()    # 每年的CPT是一样的，但是要注意和t的总长度有关系
for key,value in nodes_AS_rate_condition.items():
    value.state_numbers = Mms2Mas_mat['sum_rate'][:,int(key[17:])-1]
    value.set_CPT(None,AS_rate_condition_CPT)

for key,value in nodes_AS_rate_uncondition.items():
    value.state_numbers = [AS_rate_uncondition_value[int(key[19:])-1]]


# 初始时间设为 1
t1_CPT = np.zeros(t_total)
t1_CPT[0] = 1
nodes_t['t1'].set_CPT(None,t1_CPT)


DBN_PSHA_BN2_3.compile_net()
#%% 保存
# IMms.get_beliefs()

# 保存文件
# DBN_PSHA_BN2_3.write(ne.Stream(abspath+'/nefile/PSHA_BN2_6_general_omori_ellipse_GR_py_update.neta'))
# res,mesg = env.close_netica()


#%%  test
nodes_AS_rate_condition['AS_rate_condition20'].state_numbers
nodes_AS_rate_condition['AS_rate_condition20'].get_beliefs()

for i in nodes_AS_rate_uncondition.values():
    print(i.state_numbers)
nodes_AS_rate_uncondition['AS_rate_uncondition20'].state_numbers


Mms_dbn = DBN_PSHA_BN2_3.get_node_named('Mms')


Mms_dbn.retract_findings()


Mms_dbn.enter_finding(3)
Mms_dbn.get_beliefs()
DBN_PSHA_BN2_3.autoupdate

a=nodes_AS_rate_condition['AS_rate_condition20'].is_belief_updated
nodes_AS_rate_condition['AS_rate_condition20'].get_beliefs()

nodes_t['t20'].get_beliefs()
