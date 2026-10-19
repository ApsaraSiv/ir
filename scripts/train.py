import numpy as np
from pathlib import Path
from neural import NN, one_hot

epoch = 10500
alpha = 0.09 # learning rate

# Calculates the average squared difference between correct joint values and predicted.
def mse(y_og, y_pred):
    return np.mean((y_og - y_pred) ** 2)

# Loading the dataset to train

def data_loader(filename, robot_name):
    # skip the header row since that isnt needed.
    data = np.genfromtxt(filename, delimiter  = ",", skip_header = 1)

    target = data[:, 3:6]
    used = data[:, 0:3]

    robot_id = one_hot(robot_name)

    # Two numbers, 0 or 1 to identify the robot.
    # np.tile repeats the flag [1,0] or [0,1] based on the robot, for each sample in the data.
    flag = np.tile(robot_id, (len(data), 1))

    # Joining the flag and the x, y, z so have 5 values as the nn input.

    x = np.concatenate((flag, used), axis = 1)

    y = target
    return x, y

# Loading the small training sets first
x_scara, y_scara = data_loader("dataset/noob_train.csv", "scara")

x_ned, y_ned = data_loader("dataset/ned_train_small.csv", "ned")

# combining the data so it can be used together 
x_train = np.concatenate((x_scara, x_ned), axis = 0)
y_train = np.concatenate((y_scara, y_ned), axis = 0)


# Validation
xs_val, ys_val = data_loader("dataset/noob_validation.csv", "scara")
xn_val, yn_val = data_loader("dataset/ned_val_small.csv", "ned")

x_val = np.concatenate((xs_val, xn_val), axis = 0)
y_val = np.concatenate((ys_val, yn_val), axis = 0)

model = NN(input = 5, hidden = 8, output = 3)

losses = []
val_losses = []

for i in range(epoch):
    pred = model.forward(x_train)
    loss = mse(y_train, pred)
    losses.append(loss)

    model.backward(y_train, alpha)

    val_pred = model.forward(x_val)
    val_loss = mse(y_val, val_pred)
    val_losses.append(val_loss)

    # print the error every 10 epochs
    if i == 0 or (i + 1) % 500 == 0:
        print(f"epoch {i + 1}/{epoch}  train: {loss:.6f}  val: {val_loss:.6f}")

print("epochs run:", len(losses))
print("first loss:", losses[0])
print("final loss:", losses[-1])
print("first val loss", val_losses[0])
print("final val loss:", val_losses[-1])


