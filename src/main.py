import customtkinter as ctk
from ui import PoissonApp

def main():
    root = ctk.CTk()
    root.geometry("1300x900")
    app = PoissonApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
