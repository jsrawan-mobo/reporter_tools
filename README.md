# Reporter tools

Tools that use whisper, ffmpeg and local embeddings to turn HFunds interview videos on Google Drive into
searchable transcripts and edited clips: transcribe, search by meaning, find everyone's answer to a question,
group answers by central point, and cut + join clips into videos with subtitles.

**Setup and walkthrough: [HOWTO.md](HOWTO.md).** Every feature step by step: [docs/TESTING.md](docs/TESTING.md).

## Quick start

```bash
cp config.example.toml config.toml     # then set content_dir (your Drive "content" folder) - the only file you edit
./docker-up.sh                         # Docker: builds, starts the dashboard -> http://localhost:8501
./build-search-index.sh                # transcripts -> chunks -> embeddings (search index)
```
Without Docker: `./setup.sh && poetry install`, then `./build-search-index.sh --local` and
`poetry run streamlit run ui/app.py`.

Interview data, search index, generated videos and `config.toml` are git-ignored and never committed.

---

## Original transcription pipeline (CSV → folders → whisper → SRTs)

### Setup
Currently, only MacOS and Ubuntu are supported. To setup, simply run
```
chmod +x setup.sh
./setup.sh
```

## Environments
To connect to the correct environment, use the example .env files below as a guide on creating a custom config for your work

* .env.example - a list of all keys that can be filled
* .env.local - a config that uses the local docker for database (qdrant)
* .env.local.dev - a config that connect to the AWS dev environment
* .env.local.prod - a config that connects to the AWS prod environment


## Start the original streamlit UI
```
poetry run streamlit start index.py
```


## Create a CSV file to do conversion, example headers:
`Source_File_Path|Source_File_Name|Subject_Name|Subject_Tag|Campaign`

Folders will be created at the location of CSV file

## Run output splitter to create folders, convert audio, and run whisper and split to final versions
```
poetry run python whisper_output_splitter.py -a all -p ~/Pictures/hfunds/content/HearOurStories/Interviews_Dec_8_HearOurStories.csv
```

## For debugging you can run an individual stage with the -a flag and you can modify other flags as follows

### To split to 5 words per line, and only first 60 seconds of the project name matching 'Irina', only processing the SRT generation step.
```
poetry run python whisper_output_splitter.py -a create_srt -m 5 -n 1 -d 60  -f "Irina"  -p ~/Pictures/hfunds/content/HearOurStories/Interviews_Dec_8_HearOurStories.csv
```

## FAQ

### Translations are repeating over and over again.
https://github.com/openai/whisper/discussions/81
This happens when the model is unsure about the output (according to the compression_ratio_threshold and logprob_threshold settings). The most common failure mode is that it falls into a repeat loop, where it likely triggers the compression_ratio_threshold. The default setting tries temperatures 0, 0.2, 0.4, 0.6, 0.8, 1.0 until it gives up, at which it is less likely to be in a repeat loop but is also less likely to be correct.

### Add library via poetry
poetry add nltk
poetry update
poetry lock

##Check
