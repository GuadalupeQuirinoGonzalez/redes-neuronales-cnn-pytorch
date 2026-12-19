import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. Preparamos los datos: imágenes de dígitos escritos a mano (28x28 píxeles, 10 clases: 0 al 9)
# Espejo rápido para evitar que se trabe la descarga de MNIST
datasets.MNIST.mirrors = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/"
]
transformacion = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transformacion)
test_data  = datasets.MNIST(root='./data', train=False, download=True, transform=transformacion)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1000, shuffle=False)

# 2. Definimos la arquitectura completa de la CNN (igual que en el libro de Huijse)
class MiPrimeraCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Extractor de características espaciales
        self.extractor = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1), # [1, 28, 28] -> [8, 28, 28]
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),                              # [8, 28, 28] -> [8, 14, 14]
            
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),# [8, 14, 14] -> [16, 14, 14]
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)                               # [16, 14, 14] -> [16, 7, 7]
        )
        # Clasificador final
        self.clasificador = nn.Sequential(
            nn.Flatten(),                        # Aplana [16, 7, 7] -> vector de 784 números
            nn.Linear(16 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)                    # 10 salidas (una por cada dígito del 0 al 9)
        )

    def forward(self, x):
        x = self.extractor(x)
        x = self.clasificador(x)
        return x

modelo = MiPrimeraCNN()
criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.parameters(), lr=0.001)

# 3. Ciclo de entrenamiento (2 épocas rápidas)
print("Descargando MNIST y entrenando tu CNN...")
for epoca in range(2):
    modelo.train()
    perdida_total = 0.0
    for imagenes, etiquetas in train_loader:
        optimizador.zero_grad()          # Reinicia gradientes
        predicciones = modelo(imagenes)  # Forward pass
        perdida = criterio(predicciones, etiquetas)
        perdida.backward()               # Backpropagation (calcula gradientes)
        optimizador.step()               # Actualiza los pesos de los filtros
        perdida_total += perdida.item()
    print(f"Época {epoca+1}/2 - Pérdida promedio: {perdida_total/len(train_loader):.4f}")

# 4. Evaluamos qué tan bien aprendió con imágenes que NUNCA ha visto
modelo.eval()
correctos = 0
with torch.no_grad():
    for imagenes, etiquetas in test_loader:
        salidas = modelo(imagenes)
        predichos = salidas.argmax(dim=1)
        correctos += (predichos == etiquetas).sum().item()

precision = 100 * correctos / len(test_data)
print(f"\nPrecisión en 10,000 imágenes de prueba: {precision:.2f}%")
import matplotlib.pyplot as plt

# 5. Visualizamos 5 dígitos de prueba y la predicción de tu CNN
imagenes_muestra, etiquetas_reales = next(iter(test_loader))
with torch.no_grad():
    predicciones = modelo(imagenes_muestra[:5]).argmax(dim=1)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

# Fila superior: 5 imágenes reales y lo que predijo tu red
for i in range(5):
    axes[0, i].imshow(imagenes_muestra[i].squeeze(), cmap='gray')
    axes[0, i].set_title(f"Real: {etiquetas_reales[i].item()} | Pred: {predicciones[i].item()}")
    axes[0, i].axis('off')

# Fila inferior: los primeros 5 filtros de 3x3 que la CNN aprendió sola
filtros_aprendidos = modelo.extractor[0].weight.detach()
for i in range(5):
    axes[1, i].imshow(filtros_aprendidos[i, 0], cmap='gray')
    axes[1, i].set_title(f"Filtro aprendido #{i+1}")
    axes[1, i].axis('off')

plt.tight_layout()
plt.show()