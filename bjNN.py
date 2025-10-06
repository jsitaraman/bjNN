import numpy as np

class bjNN:
    def __init__(self, layer_dims=[],activation=None):
        """
        simple neural network
        initialize as
        nn=bjNN(layer_dims=[1,32,32,1],activation=['relu',relu','linear']
        this means
        1 input to 1 output mapping
        2 hidden layers with 32 nodes each
        2 hidden layers have 'relu' activation
        output layer has 'linear actiavation'
        """
        self.layer_dims = layer_dims
        self.nl = len(layer_dims) - 1  # number of weight layers
        self.w = []     # weights and biases
        self.dw= []     # change to weights and biases 
        self.dwc=[]     # blended weights and biases from ADAM algorithm
        self.ds=[]      # blended variance 
        self.activ=[]
        self.iter=0
        for l in range(1, len(layer_dims)):
            lprev = layer_dims[l-1]
            lcurr = layer_dims[l]
            # weights + bias included as extra column
            np.random.seed(42)
            wts=np.random.randn(lcurr, lprev+1) #*2.0/np.sqrt(lcurr)
            wts[:,-1]=0.0
            self.w.append(wts)
            self.dw.append(np.zeros((lcurr,lprev+1)))
            self.dwc.append(np.zeros((lcurr,lprev+1)))
            self.ds.append(np.zeros((lcurr,lprev+1)))
            if activation==None:
              if l != self.nl:
                 self.activ.append('relu')
              else:
                self.activ.append('linear')
            else:
                self.activ.append(activation[l-1])
    def activation(self, z, func='sigmoid2', type='forward'):
        """
        Equations for several activation functions
        type='forward' means function value
        type='backward' means derivative of functions
        """
        if func == 'sigmoid':
            if type == 'forward':
                return 1.0 / (1.0 + np.exp(-z))
            elif type == 'derivative':
                a = 1.0 / (1.0 + np.exp(-z))
                return a * (1 - a)
        if func == 'sigmoid2':
            if type == 'forward':
                return 4.0 / (1.0 + np.exp(-z))-2.0
            elif type == 'derivative':
                a = 1.0 / (1.0 + np.exp(-z))
                return 4*a * (1 - a)
        elif func == 'relu':
            if type == 'forward':
                return np.maximum(0, z)
            elif type == 'derivative':
                return (z > 0).astype(float)
        elif func == 'tanh':
            if type == 'forward':
                return np.tanh(z)
            elif type == 'derivative':
                return 1.0 - np.tanh(z) ** 2
        elif func == 'sin':
            if type== 'forward':
                return np.sin(z)
            elif type=='derivative':
                return np.cos(z)
        elif func == 'linear_scaled':
            if type== 'forward':
               return z*0.1
            else:
               return 0.1
        elif func == 'linear_x':
            a=0.01
            b=0.1
            mid=(a+b)*0.5
            diff=(b-a)*0.5
            if type== 'forward':
               return z*(np.sign(z)*diff+mid)
            else:
               return (np.sign(z)*diff+mid)
        elif func== 'linear':
            if type== 'forward': 
               return z
            else:
               return 1
        else:
            raise ValueError(f"Unknown activation '{func}'")

    def forward(self, inputs=None):
        """
        Forward pass of a neural network
        Inference mode

        z -> pre-activation state
        a -> post-activation state
    
        a_0 = [inputs;1]
        for l=1:nlayers
          z_l = w[l]*[a[l-1];1]
          a_l = g(z_l)
        end
        
        """
        if inputs is None:
            raise ValueError("No inputs for forward pass")
        if inputs.shape[0] != self.layer_dims[0]:
            raise ValueError(
                f"Input dimensionality is wrong {inputs.shape}, "
                f"need ({self.layer_dims[0]}, m)"
            )
        m = inputs.shape[1]  # batch size
        # setup storage for forward pass
        self.z = [None]
        self.a = [inputs]
        # add bias row
        aprev = np.vstack((inputs, np.ones((1, m))))
        for l in range(self.nl):
            z = np.dot(self.w[l], aprev)
            a = self.activation(z,func=self.activ[l])
            # cache this for back propagation
            self.z.append(z)
            self.a.append(a)
            # add bias row for next layer
            aprev = np.vstack((a, np.ones((1, m))))
        # return activations at last layer
        return self.a[-1]

    def loss(self,outputs=None):
        """
        Mean square error loss function
        0.5*(y-y_{true})**2
        """
        if outputs is None:
            raise ValueError("No outputs for forward pass")
        if outputs.shape[0] != self.layer_dims[-1]:
            raise ValueError(
                f"Input dimensionality is wrong {outputs.shape}, "
                f"need ({self.layer_dims[0]}, m)"
            )
        self.outputs=outputs
        m=self.outputs.shape[1]
        return 0.5*np.sum((outputs-self.a[-1])*(outputs-self.a[-1]))/m

    def backward(self):
        """
        Standard back propagation algorithm
        m = nsamples
        dJ_dal = (y-y_{true})
        for l=nl:-1:1
          gprime = activation(z(l)) % g'(z)
          dJ_dzl = dJ_dal.*gprime % element wise product
          a_prev = [a[l-1];1]
          dw[l-1] = dJ*a_prev'/m
          dJ_dal  = w[l]'*dJ_dzl;
        end

        """
        m=self.outputs.shape[1]
        dJ_dal = (self.a[-1]-self.outputs) # (noutput,m)
        for l in range(self.nl,0,-1): # l = L, L-1,..,1
            idx=l-1
            # derivative of activation function
            gprime=self.activation(self.z[l],func=self.activ[idx],type='derivative')
            # derivative of cost w.r.t  pre-activation state
            dJ_dzl = dJ_dal*gprime
            a_prev = np.vstack((self.a[l-1], np.ones((1, m))))
            self.dw[idx][...]=np.dot(dJ_dzl,a_prev.T)/m
            # derivative of cost w.r.t previous activation state
            dJ_dal = np.dot(self.w[idx][:,:-1].T,dJ_dzl)
        return self.dw

    def update(self, lr=0.01):
        """
        Simple gradient descent

        """
        nl=len(self.w)
        for l in range(nl):
            self.w[l] = self.w[l] - lr*self.dw[l]

    def adam_update(self,lr=0.01):
        """
        Adam optimzer
        
        beta=0.9
        beta2=0.999
        eps = 1e-8

        dwc = beta*dwc + (1-beta)*dw 
        ds  = beta2*ds + (1-beta2)*(dw.*dw) 
        
        dwp = dwc/(1-beta**t)
        dsp = ds/(1-beta2**t)
        
        w = w  - alpha* dwp/(sqrt(dsp)+ eps)

        References:
        Kingma & Ba, 2015

        """
        self.iter=self.iter+1
        t=self.iter
        nl=len(self.w)
        beta=0.9
        beta2=0.999
        eps=1e-8
        for l in range(nl):
            self.dwc[l]=self.dwc[l]*beta + (1-beta)*self.dw[l]
            self.ds[l]=self.ds[l]*beta2 + (1-beta2)*(self.dw[l]*self.dw[l])
            dwp=self.dwc[l]/(1-beta**t)
            dsp = self.ds[l]/(1-beta2**t)
            self.w[l]=self.w[l] - lr*dwp/(np.sqrt(dsp)+eps)
            
    def perturb(self):
        """
        perturb to jolt weights
        """
        self.w = [w + (np.random.rand(*w.shape)-0.5)*0.005 for w in self.w]        

    def update_with_line_search(self, X, Y, lr=0.01, max_increase=2.0, tol=1e-6):
        """
        update weights using gradient descent with a simple line search.

        x, y : input and target data (needed to compute tentative loss)
        lr : initial learning rate
        max_increase : factor to increase lr during line search
        tol : minimum improvement threshold
        """
        # Compute current loss
        pred = self.forward(X)
        current_loss = self.loss(Y)

        # Try increasing lr until loss stops improving
        best_lr = lr
        improved = True

        while improved:
            # Tentative update
            tentative_w = [w - best_lr * dw for w, dw in zip(self.w, self.dw)]
            
            # Temporarily assign weights for loss computation
            old_w = self.w
            self.w = tentative_w
            self.forward(X)
            tentative_loss = self.loss(Y)
            #print(f"Tent loss {tentative_loss} current lr {best_lr}")

            if tentative_loss < current_loss - tol:
                # If improvement, try larger lr
                current_loss = tentative_loss
                best_lr *= max_increase
            else:
                # No improvement, revert weights
                best_lr /=max_increase
                self.w = old_w
                improved = False

        # Finally, update weights with best_lr found
        self.w = [w - best_lr * dw for w, dw in zip(self.w, self.dw)]
        return best_lr, current_loss
