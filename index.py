def main():
    """Launch the desktop application."""
    from ui_main import FraudDetectionApp

    app = FraudDetectionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
