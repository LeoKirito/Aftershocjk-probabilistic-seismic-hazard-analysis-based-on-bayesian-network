# -*- coding: utf-8 -*-
"""
Created on Sun 12nd 4  2023

@author: Kirito
此程序用来构建BN_RISKALL Chapter1的BN  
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
from function import Distribution
from scipy.stats import norm

def eps_CPT_collect(lowerbound,upperbound,gap):
    '''
    本函数用来生成两端collect的正态分布离散概率列表
    lowerbound : 下界
    upperbound : 上界
    gap :离散区间大小
    
    -------
    eps_CPT:eps的离散概率

    '''
    intervals = np.round(np.arange(lowerbound,upperbound+0.001,gap),2).tolist()
    num_intervals = len(intervals)-1
    eps_CPT = np.zeros(num_intervals)
    eps_CPT[0]=norm.cdf(intervals[1])
    for i in range(1,num_intervals-1):
        eps_CPT[i] = norm.cdf(intervals[i+1]) - norm.cdf(intervals[i])
    eps_CPT[num_intervals-1] = 1-norm.cdf(intervals[-2])
    return eps_CPT

abspath = os.getcwd()  # 获取当前路径
rootpath = os.path.abspath('..')  # 获取上级路径

env = ne.Environ('***')  #填入netica密钥
filepath = abspath+'/nefile/PSHA_chapter1.2_IM_AUxian_ellipse.neta'
PSHA_BN1_6 = ne.Net('PSHA_BN1_6',file=filepath,options='NO_VISUAL_INFO')
nodes_PSHA_BN1_6 = PSHA_BN1_6.nodes
# 读取节点
Site = PSHA_BN1_6.get_node_named('Site')
Seismic_zone = PSHA_BN1_6.get_node_named('Seismic_zone')
Source = PSHA_BN1_6.get_node_named('Source')
Total_annual_rate = PSHA_BN1_6.get_node_named('Total_annual_rate')
Magnitude = PSHA_BN1_6.get_node_named('M')
Distance = PSHA_BN1_6.get_node_named('R')
Epsilon = PSHA_BN1_6.get_node_named('Epsilon')
Delta = PSHA_BN1_6.get_node_named('Delta')
Phi = PSHA_BN1_6.get_node_named('Phi')
Theta = PSHA_BN1_6.get_node_named('Theta')
IM1 = PSHA_BN1_6.get_node_named('IM1')

# 添加CPT
rate = 1.3445246757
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
Magnitude_CPT = df.values.flatten()  #改写成一维数组
Magnitude.set_CPT(None,Magnitude_CPT)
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
Theta.equation = 'Theta (Phi, Delta) = (Phi - Delta -180)>0? Phi-Delta-180:180+Phi-Delta'
Theta.equation_to_table(100, 0, 0)
# Epsilon 的概率
# Epsilon.intervals = np.round(np.arange(-2.5,2.51,0.2),2).tolist()  # 用round是为了避免出现0.999999999999996这种情况
# Epsilon.intervals = np.round(np.arange(-2,2.01,0.2),2).tolist()   #（-2,2）区间
Epsilon.intervals = np.round(np.arange(-2,2.01,0.2),2).tolist()     #（-3,3）区间
# Epsilon.intervals = np.round(np.arange(-3.5,3.51,0.2),2).tolist()     #（-3.5,3.5）区间
# Epsilon.equation = 'P (Epsilon | ) = NormalDist(Epsilon,0,1)'
# Epsilon.equation_to_table(100, 0, 0)
# 如果要把eps两端的概率放到首尾区间则用以下程序
# eps_CPT = eps_CPT_collect(-3.5, 3.5, 0.2)
eps_CPT = eps_CPT_collect(-2, 2, 0.2)
Epsilon.set_CPT(None, eps_CPT)


# M,R,Theta,ε  to  IM 的概率  此处采用的是椭圆方程 
IM_interval = np.concatenate((np.linspace(0, 0.08,5), np.linspace(0.1, 1.2, 12)))  #[0,0.02,0.04...0.1,0.2,0.3...1.2]
IM_interval = np.insert(IM_interval,1,0.01)   #IM的分布
IM1.intervals = IM_interval
# IM1_prob = np.load('IM_prob_ellipse_GR.npy')   #这个对应于epsilon也要改
IM1_prob = np.load('IM_prob_ellipse_GR_R_20_Theta_18_eps_-2_2.npy')    #R_20_Theta_18_eps_-2_2
IM1_CPT = IM1_prob.flatten()
IM1.set_CPT(None, IM1_CPT)

PSHA_BN1_6.compile_net()

# IM1.get_beliefs()

# 保存文件
# PSHA_BN1_6.write(ne.Stream(abspath+'/nefile/PSHA_BN1_6_ellipse_GR_R_20_Theta_18_eps_-2_2_collect11.neta'))  #命名和R,Theta,epsilon的分段有关
# res,mesg = env.close_netica()

#%%




