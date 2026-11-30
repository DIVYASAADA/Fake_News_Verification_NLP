"""Generates data/sample_data.csv, a small DEMO dataset so the app runs out of the box.
For real results use the Kaggle 'Fake and Real News' dataset (see README)."""
import random
import pandas as pd

random.seed(7)
FAKE = [
    "SHOCKING: Government secretly adding mind-control chemicals to tap water, insiders reveal!",
    "You won't believe what doctors are hiding from you about this one weird trick that cures all diseases overnight.",
    "Celebrity caught in massive cover-up and the mainstream media refuses to report it!!!",
    "Share this before they delete it: the truth about the stolen election is finally out.",
    "Anonymous sources claim aliens have signed a secret treaty with world leaders.",
    "BREAKING: Miracle pill melts fat in three days and big pharma is furious.",
    "Scientists hate him: local man discovers free energy machine that banks want banned.",
    "The deep state is planning a fake pandemic to control your life, whistleblower warns.",
    "Politician EXPOSED in explosive leaked video that the media does not want you to see!",
    "This secret ingredient in your food is slowly poisoning your family and nobody is talking about it.",
    "Wake up people! They are lying to you about everything and the proof is right here.",
    "100% proven: vaccines contain microchips to track every citizen, says viral post.",
    "Bank collapse imminent as elites quietly move gold overseas while you are kept in the dark.",
    "Unbelievable! Famous actor dead at 40 in tragic hoax, click to see more.",
    "Humiliating defeat for opponents as hero destroys them in epic rant that went viral worldwide.",
    "Doctors stunned: drinking lemon water at midnight cures cancer, claims shocking new report.",
]
REAL = [
    "The Federal Reserve held interest rates steady on Wednesday, citing steady job growth and moderating inflation.",
    "According to the Ministry of Health, vaccination coverage rose to 87 percent in the last quarter.",
    "The city council voted 7-2 on Tuesday to approve a new budget for road repairs and public transport.",
    "Researchers at the university published their findings in a peer-reviewed journal after a three-year study.",
    "The company reported quarterly revenue of 4.2 billion dollars, slightly above analyst expectations.",
    "Police said the investigation is ongoing and no arrests have been made so far.",
    "The prime minister met with trade officials on Monday to discuss tariffs on imported steel.",
    "Officials said the new bridge is expected to open to traffic by the end of next year.",
    "The central bank said in a statement that economic growth is projected at 6.5 percent this year.",
    "A spokesperson for the airline confirmed that flights resumed after a brief delay caused by weather.",
    "The court is scheduled to hear arguments in the case next month, according to a filing.",
    "Election officials certified the results on Friday after completing a routine audit of ballots.",
    "The report, released by the statistics bureau, shows unemployment fell to 5.1 percent in October.",
    "Engineers said the satellite was launched successfully and will begin transmitting data within weeks.",
    "Local schools will reopen on Monday following a two-week closure for maintenance, the district announced.",
    "The senator told reporters that the proposed bill would be debated in committee before a full vote.",
]
SHARED = [
    "The announcement came late in the evening.",
    "Many people shared their reactions online.",
    "The matter has drawn attention across the country.",
    "It is not yet clear what will happen next.",
    "The event took place earlier this week.",
    "Several groups have asked for more details.",
]


def make(pool, label, n):
    rows = []
    for _ in range(n):
        parts = random.sample(pool, random.randint(3, 5)) + random.sample(SHARED, random.randint(1, 2))
        random.shuffle(parts)
        rows.append({"text": " ".join(parts), "label": label})
    return rows


df = pd.DataFrame(make(FAKE, 0, 150) + make(REAL, 1, 150)).drop_duplicates("text")
df.sample(frac=1, random_state=1).to_csv("data/sample_data.csv", index=False)
print("rows:", len(df))
