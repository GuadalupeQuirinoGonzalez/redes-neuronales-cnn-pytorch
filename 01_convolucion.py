import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1. Imagen sintética de 8x8: mitad negra (0), mitad blanca (1)
imagen = torch.zeros((1, 1, 8, 8))
imagen[:, :, :, 4:] = 1.0 

# 2. Capa convolucional con 1 filtro de 3x3 sin sesgo
conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)

# 3. Filtro detector de bordes verticales
filtro_vertical = torch.tensor([[[[-1.0, 0.0, 1.0],
                                  [-1.0, 0.0, 1.0],
                                  [-1.0, 0.0, 1.0]]]])
conv.weight = nn.Parameter(filtro_vertical)

# 4. Aplicamos la convolución
resultado = conv(imagen)

print("Tamaño original:", imagen.shape)
print("Tamaño después de convolución:", resultado.shape)

# 5. Mostramos la gráfica en una ventana
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(imagen.squeeze().detach().numpy(), cmap='gray')
axes[0].set_title("Entrada (8x8)")

axes[1].imshow(resultado.squeeze().detach().numpy(), cmap='gray')
axes[1].set_title("Salida Convolución (6x6)")

plt.show()