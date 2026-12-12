---
title: BharatBoard AI
emoji: 🎲
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# 🎲 BharatBoard AI

A RAG chatbot about Indian traditional board games and popular board/card games.

## Stack
Gemini 2.5 Flash, Gemini embeddings, ChromaDB, Markdown and Gradio.

## Deploy
1. Upload `app.py`, `requirements.txt`, `README.md`,
   `indian_board_games.md`, and your `image_games.webp`.
2. In Space Settings → Variables and secrets, add `GEMINI_API_KEY`.
3. Wait for the Space to build.

ChromaDB is rebuilt from the Markdown knowledge base at startup.
Never commit API keys to this repository. Free Spaces may sleep after inactivity.
