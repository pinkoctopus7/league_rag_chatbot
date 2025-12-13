# RAG-Augmented League of Legends Chatbot
While playing League of Legends, I and my other League of Legends-addicted friends thought about how useful it would be to have a League of Legends chatbot. It would quickly answer our queries regarding League of Legends without manually opening the [Wiki](https://leagueoflegends.fandom.com/wiki/League_of_Legends_Wiki) and going to the relevant section.

This is a simple naive implementation of that idea, using Ollama, LangChain and Streamlit.

First, in `scraper_bs.py` (or `scraper_sel.py`), we scrape some champion data from the Wiki, using defined URLs. The scraped data is then entered into a persistent vector database.

Then, the Chatbot (powered by qwen3) in `chatbot.py` is augmented using RAG by this vector database, and it will be able to (somewhat) answer questions about the game.

# Pre-requisites
Install Ollama on your local machine from the [official website](https://ollama.com/). And then pull the desired model (in this repository, we use Qwen3:8b):

```bash
ollama pull qwen3:8b
```

Install the dependencies using pip:

```bash
pip install -r requirements.txt
```

# Run
Run the scraping script: (Feel free to edit the urls in urls_to_scrape as you wish)

```bash
python scraper_bs.py
```

Run the Streamlit app:

```bash
streamlit run chatbot.py
```

Try some questions like:  
1. What are Annie's skin names?
2. What are Ashe's abilities?
3. Tell me some trivia about Amumu.

# Update log
(*13 Dec 2025*) Model hallucinates less, gives less misinformation and instead more quality responses using:
- A **stronger model** (qwen3:8b)
- A parser that **ignores more UI elements** and focuses on body content (BeautifulSoup)
- A **keyword-based retriever** (BM25) instead of an embedding-based retriever, that seems to work better for wikis  
- An **decreased chunk size and overlap size**, but with **increased top-k** retrieved documents

However, the model still seems to **struggle with contextual information** e.g. which button corresponds to which ability, and whether a phrase refers to a champion's skin or not.  

(*7 Oct 2025*) As you can tell if you run the code, the bot still finds errors retrieving the right chunks... I will think about how to make this better sometime