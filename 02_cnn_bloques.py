import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1. Creamos una imagen de 16x16 con un cuadrado blanco en el centro
imagen = torch.zeros((1, 1, 16, 16))
imagen[:, :, 4:12, 4:12] = 1.0  # Un cuadro blanco de 8x8 en medio

# 2. Definimos los 3 bloques fundamentales de una CNN
conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)
filtro_vertical = torch.tensor([[[[-1.0, 0.0, 1.0],
                                  [-1.0, 0.0, 1.0],
                                  [-1.0, 0.0, 1.0]]]])
conv.weight = nn.Parameter(filtro_vertical)

relu = nn.ReLU()
pool = nn.MaxPool2d(kernel_size=2, stride=2)

# 3. Pasamos la imagen paso a paso por cada capa
paso1_conv = conv(imagen)
paso2_relu = relu(paso1_conv)
paso3_pool = pool(paso2_relu)

print("1. Entrada original:  ", imagen.shape)
print("2. Tras Conv2d (p=1): ", paso1_conv.shape)
print("3. Tras ReLU:         ", paso2_relu.shape)
print("4. Tras MaxPool2d(2): ", paso3_pool.shape)

# 4. Visualizamos las 4 etapas juntas
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
etapas = [imagen, paso1_conv, paso2_relu, paso3_pool]
titulos = ["1. Entrada (16x16)", "2. Conv2d (16x16)", "3. ReLU (16x16)", "4. MaxPool (8x8)"]

for ax, img, titulo in zip(axes, etapas, titulos):
    ax.imshow(img.squeeze().detach().numpy(), cmap='gray')
    ax.set_title(titulo)

plt.tight_layout()
plt.show()