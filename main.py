from interface import create_unified_interface
def launch_app():
    """Lance l'application Gradio"""
    print("🌐 Démarrage de PastureAI...")
    print("🔄 Chargement de l'interface, veuillez patienter...")
    
    demo = create_unified_interface()
    
    demo.launch()


if __name__ == "__main__":
    launch_app()