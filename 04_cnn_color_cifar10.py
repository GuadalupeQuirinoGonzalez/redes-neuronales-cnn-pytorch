import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt

# 1. Creamos un Dataset a Color (RGB - 3 canales) usando los datos que YA tienes en ./data
class MNISTColor(Dataset):
    def __init__(self, mnist_dataset):
        self.mnist = mnist_dataset

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        img_gris, etiqueta = self.mnist[idx]  # [1, 28, 28]
        # Convertimos a 3 canales (Rojo, Verde, Azul) asignando un color distinto al trazo
        img_rgb = torch.zeros((3, 28, 28))
        canal_color = idx % 3  # 0=Rojo, 1=Verde, 2=Azul
        img_rgb[canal_color] = img_gris.squeeze(0)
        return img_rgb, etiqueta

print("Paso 1/4: Cargando imágenes desde ./data y convirtiéndolas a RGB (3 canales)...")
mnist_train = datasets.MNIST(root='./data', train=True, download=False, transform=transforms.ToTensor())
mnist_test  = datasets.MNIST(root='./data', train=False, download=False, transform=transforms.ToTensor())

train_data = MNISTColor(mnist_train)
test_data  = MNISTColor(mnist_test)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1000, shuffle=False)

# 2. Arquitectura CNN Avanzada para 3 canales (RGB) con BatchNorm2d y Dropout
class CNNColorAvanzada(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = nn.Sequential(
            # Bloque 1: entra RGB (3 canales) -> salen 16 mapas de características
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),  # Estabiliza y acelera el aprendizaje
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Bloque 2: entran 16 canales -> salen 32 mapas de características
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(),                        # [32, 7, 7] -> vector de 1,568 valores
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),                     # Apaga 30% de neuronas al entrenar para evitar sobreajuste
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.clasificador(self.extractor(x))

modelo = CNNColorAvanzada()
criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.parameters(), lr=0.001)

# 3. Entrenamiento (3 épocas rápidas)
print("\nPaso 2/4: Entrenando tu CNN RGB con BatchNorm y Dropout (3 épocas)...")
for epoca in range(3):
    modelo.train()
    perdida_total = 0.0
    for imagenes, etiquetas in train_loader:
        optimizador.zero_grad()
        predicciones = modelo(imagenes)
        perdida = criterio(predicciones, etiquetas)
        perdida.backward()
        optimizador.step()
        perdida_total += perdida.item()
    print(f"  Época {epoca+1}/3 - Pérdida promedio: {perdida_total/len(train_loader):.4f}")

# 4. Evaluación en 10,000 imágenes a color
print("\nPaso 3/4: Evaluando precisión en 10,000 imágenes RGB de prueba...")
modelo.eval()
correctos = 0
with torch.no_grad():
    for imagenes, etiquetas in test_loader:
        salidas = modelo(imagenes)
        predichos = salidas.argmax(dim=1)
        correctos += (predichos == etiquetas).sum().item()

print(f"  Precisión final en imágenes RGB: {100 * correctos / len(test_data):.2f}%")

# 5. Visualizamos 5 imágenes a color (RGB) y lo que predijo tu red
print("\nPaso 4/4: Abriendo ventana con predicciones visuales a color...")
imagenes_muestra, etiquetas_reales = next(iter(test_loader))
with torch.no_grad():
    predicciones = modelo(imagenes_muestra[:5]).argmax(dim=1)

fig, axes = plt.subplots(1, 5, figsize=(13, 3.5))
for i in range(5):
    # Reordenamos canales (C, H, W) -> (H, W, C) para dibujar RGB en matplotlib
    img_rgb = imagenes_muestra[i].permute(1, 2, 0).numpy()
    axes[i].imshow(img_rgb)
    axes[i].set_title(f"Real: {etiquetas_reales[i].item()} | Pred: {predicciones[i].item()}")
    axes[i].axis('off')

plt.tight_layout()
plt.show()
# 6. Guardamos solo los pesos aprendidos por la CNN
torch.save(modelo.state_dict(), "modelo_cnn_rgb.pth")
print("Modelo guardado exitosamente como modelo_cnn_rgb.pth")