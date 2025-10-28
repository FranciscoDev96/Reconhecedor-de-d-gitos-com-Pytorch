import tkinter as tk
from PIL import Image, ImageDraw
import torch
import torchvision.transforms as transforms

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(28*28, 128)
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.fc2(x)

        return x
    
model = Net()
model.load_state_dict(torch.load('mnist_model.pth'))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

class PaintApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Desenhe um npumero (0-9)")

        self.canvas = tk.Canvas(root, width=280, height=280, bg='white')
        self.canvas.pack()

        
        
        self.predict_button = tk.Button(root, text="Prever número", command=self.predict)

        self.predict_button.pack(side='left')
        self.clear_button = tk.Button(root, text="Limpar", command=self.clear)
        self.clear_button.pack(side='right')

        self.image = Image.new("RGB", (280, 280), "white")
        self.draw =ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

    def paint(self, event):

        x1, y1 = (event.x - 8), (event.y - 8)
        x2, y2 = (event.x + 8), (event.y + 8)
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', width=0)
        self.draw.ellipse([x1, y1, x2, y2], fill='black')

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill='white')

    def predict(self):
        img = self.image.copy()
        img = Image.eval(img, lambda x: 255 - x)
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            _, predicted = torch.max(output, 1)
        print("Número previsto:", predicted.item())

    
root = tk.Tk()
app = PaintApp(root)
root.mainloop()

