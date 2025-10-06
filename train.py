import numpy as np
import matplotlib.pyplot as plt
from bjNN import bjNN
import sys
#
# read the data file
np.random.seed(42)
dat=np.loadtxt(sys.argv[1])
alpha=dat[150:-150,0]
coeff=dat[150:-150,1]
#alpha=dat[:,0]
#coeff=dat[:,1]
N=len(alpha)
alpha=np.reshape(alpha,(1,N))
coeff=np.reshape(coeff,(1,N))
plt.plot(alpha[0],coeff[0],'b.')
#
X=alpha/180.0
Y=coeff
#
# Assume X and Y are numpy arrays
N = X.shape[1]
train_size = int(0.8*N)
# Shuffle indices initially to split train/validation
idx = np.random.permutation(N)
train_idx = idx[:train_size]
val_idx = idx[train_size:]
#
X_train, Y_train = X[:,train_idx], Y[:,train_idx]
X_val, Y_val = X[:,val_idx], Y[:,val_idx]
#
lss_train = []
lss_val = []
#
num_epochs = 5000
lr_init = 0.01
#
nn=bjNN(layer_dims=[1,32,32,1],activation=['relu','relu','linear'])
#
for epoch in range(num_epochs):
    # Shuffle training data each epoch
    #idx_train = np.random.permutation(len(X_train))
    X_epoch = X_train #[:,idx_train]
    Y_epoch = Y_train #[:,idx_train]
    # Forward and backward pass on training set
    nn.forward(X_epoch)
    loss_train=nn.loss(Y_epoch)        
    nn.backward()
    # Update weights with line search
    #best_lr, loss_train = nn.update_with_line_search(X_epoch, Y_epoch, lr=lr_init)
    best_lr=lr_init
    nn.adam_update(lr=lr_init)
    # Store training loss
    lss_train.append(loss_train)

    # Compute validation loss without updating weights
    nn.forward(X_val)
    loss_val = nn.loss(Y_val)
    lss_val.append(loss_val)

    # Print progress every 100 epochs
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Train Loss={loss_train:.6f}, Val Loss={loss_val:.6f}, LR={best_lr:.5f}")
    #if epoch %10 ==0:
    #    nn.perturb()

Yfinal=nn.forward(X)
plt.plot(alpha[0],Yfinal[0],'r')
plt.show()
plt.figure()
plt.semilogy(lss_train)
plt.semilogy(lss_val)
plt.show()
