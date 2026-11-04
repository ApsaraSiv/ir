from train_network import load_combined
from sklearn.neural_network import MLPRegressor
import time

SIZES = ['small', 'medium', 'large']

X_train, y_train = load_combined('medium', 'train')
X_val, y_val = load_combined('medium', 'val')

# testing various parameters for the model
trials = [
    ('baseline (64,64) lr=0.001 relu', dict(hidden_layer_sizes=(64, 64), activation='relu', learning_rate_init=0.001)),
    ('smaller (32,32) lr=0.001 relu', dict(hidden_layer_sizes=(32, 32), activation='relu', learning_rate_init=0.001)),
    ('bigger (128,64) lr=0.001 relu', dict(hidden_layer_sizes=(128, 64), activation='relu', learning_rate_init=0.001)),
    ('baseline, higher lr=0.01', dict(hidden_layer_sizes=(64, 64), activation='relu', learning_rate_init=0.01)),
    ('baseline, lower lr=0.0001', dict(hidden_layer_sizes=(64, 64), activation='relu', learning_rate_init=0.0001)),
    ('baseline, tanh activation', dict(hidden_layer_sizes=(64, 64), activation='tanh', learning_rate_init=0.001)),
]

# Loop through each dataset size
for size in SIZES:
    print(f"\n==================================================")
    print(f" Evaluating on: {size.upper()} dataset")
    print(f"==================================================")

    # load the combined scara-ned dataset
    X_train, y_train = load_combined(size, 'train')
    X_val, y_val = load_combined(size, 'val')

    # Evaluate R^2 (coefficient of determination)
    print(f'{"Trial":40s} {"R2":>8s} {"time(s)":>8s}')
    for name, params in trials:
        t0 = time.time()
        model = MLPRegressor(max_iter=2000, random_state=42, solver='adam', **params)
        model.fit(X_train, y_train)
        r2 = model.score(X_val, y_val)
        dt = time.time() - t0
        print(f'{name:40s} {r2:8.4f} {dt:8.1f}')

