from server.main import app

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("server.py:app", host="0.0.0.0", port=port, reload=False)
