# A ten-minute reference, written by hand

The kit does not ship a dialect test set, and it does not want one that contains someone
else's voice. A reference you type yourself, kept outside this repository, is how you
measure a model.

1. Choose about ten minutes of speech you have the right to transcribe. Do not commit the
   audio or the text.
2. Listen, and type the words you hear. Use Arabic script. Do not write a speaker's name,
   a place that identifies a person, or anything you would not want in a log.
3. Short clips are easier to check than one long file. One or two minutes each is enough.
   Ten minutes in total is enough for a first comparison.
4. Save each clip as audio next to a UTF-8 text file with the same name: `clip.wav` and
   `clip.txt`, in a folder that is not inside this repository.
5. Score it:

```bash
python tools/dialect_eval.py ~/references --model small --model large-v3-turbo
```

The tool prints word and character error rates, raw and after Arabic normalisation (alef
forms, `ة`/`ه`, `ى`/`ي`, tatweel and diacritics). It does not copy the folder anywhere.

`evaluate_transcript(reference, hypothesis)` is the same scores for two strings, if you
already have both texts.
