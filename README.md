## update 5.9
This repository implements the optimized site selection for additional AED deployment in Haidian District, Beijing, and provides three types of solution methods.
Gurobi (integer programming with service-radius filtering)
GA (Genetic Algorithm)
DRL (Attention-based deep reinforcement learning, PyTorch)
# AEDNet
This project is the code for the study: 
Optimization of AED Based on Deep Reinforcement Learning—Case Study of Haidian District Beijing
The overall pipeline of data preprocessing, model construction, and visualization is shown below :
![alt text](image/image1.png)

Selected visualization results (see more in the image/ folder)

![Figure 10. 	AED Facility Distribution Map](image/image6.png)
# Environment & Dependencies
conda create -n MCBLP python==3.7(only supported for python 3.7)  
conda activate MCBLP  
conda install pytorch==1.8.0 torchvision==0.9.0 torchaudio==0.8.0 cudatoolkit=11.1 -c pytorch -c conda-forge  
pip install scipy  
pip install networkx  
pip install tensorboardX  
pip install tensorboard  
pip install tensorflow  
pip install tqdm  
# Training set generation
random101.py
# train
train.py
# go to run
run.py
# Quick Run Results
DRL：Billboards_MCLP_DRL.ipynb  
Gurobi：Billboards_MCLP_solver.ipynb  
GA：Billboards_MCLP_GA.ipynb  

## Acknowledgements

The core algorithm of this project is supported by the [HiSpot](https://github.com/HIGISX/hispot) library.  
We sincerely thank HiSpot for providing essential algorithmic support for location optimization research and applications.
