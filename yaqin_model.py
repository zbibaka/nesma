"""What Yaqin's small model reads, and the only answers it may give.

The model understands, the rules decide: it never writes a reply, never saves a number, never releases a payment.
Used by yaqin_train.py (training rows) and later by the page. Run this file to self-check.
"""
import json

from number_fixer import fix

# ---- the alert call: one letter ----

LETTERS = {"me": "A", "not_me": "B", "unsure": "C", "yes": "D", "no": "E", "who": "F", "prove": "G", "what": "H", "alone": "I", "told_bank": "J",
           "told_prize": "K", "told_job": "L", "told_family": "M", "told_other": "N", "unclear": "O"}
MEANS = {
    "me": "they made this payment themselves", "not_me": "they did not make this payment", "unsure": "they don't know or don't remember",
    "yes": "yes", "no": "no",
    "who": "they ask who is calling, or if it is a robot", "prove": "they doubt it is really the bank, or ask for proof",
    "what": "they ask which payment, or to repeat",
    "alone": "nobody told them to pay, it was their own idea",
    "told_bank": "someone who says he is from the bank, the police or an office told them to pay",
    "told_prize": "they pay to receive a prize, a gift or a win", "told_job": "they pay to get a job, a contract, a visa or an investment",
    "told_family": "a relative or a friend asked for the money", "told_other": "somebody else told them to pay, or it is not clear who",
    "unclear": "none of these, or it can't be understood",
}
MOMENTS = {  # moment -> the question Yaqin just asked, the acts possible there
    "yours": ("Is this payment yours?", ["me", "not_me", "unsure", "who", "prove", "what", "unclear"]),
    "told": ("Who told you to pay this?", ["alone", "told_bank", "told_prize", "told_job", "told_family", "told_other", "not_me", "who", "prove", "what", "unclear"]),
    "block": ("The payment is stopped. Block the card too?", ["yes", "no", "who", "prove", "what", "unclear"]),
}
TEMPERATURE = 1.45  # for the model "cal": divide the letters' scores by it, and its % is close to how often it's right (fitted on hand3, 2026-12-29)
CALL = """You help a bank's phone assistant in Morocco. It calls customers about a strange payment. The customer speaks Darija, and speech recognition wrote down the words, sometimes with mistakes.
Say what the customer means. Answer with one letter only. If you are not sure, answer O."""


def call_prompt(text: str, at: str, payment: str) -> list[dict]:
    question, acts = MOMENTS[at]
    choices = "\n".join(f"{LETTERS[a]}: {MEANS[a]}" for a in acts)
    return [{"role": "system", "content": CALL}, {"role": "user", "content": f"Payment: {payment}\nQuestion: {question}\nCustomer: {text}\n\n{choices}"}]


# ---- the number challenge: one small JSON object ----

REPLIES = {"who": "who are you", "robot": "are you a robot", "why": "why do you want the number", "bank": "are you a bank", "real": "is it a real number",
           "privacy": "do you record me, what happens to my voice", "what": "what do I have to do", "hello": "hello, how are you", "thanks": "thank you",
           "stop": "I want to stop", "other": "a question or a chat about anything else", "again": "what did you say, repeat"}
NUMBER = """A caller reads a 16-digit number in Darija, in 8 pairs. Speech recognition wrote down the words, sometimes with mistakes. Say what the caller means. Answer with one JSON object only:
{"act":"correct","place":3,"new":"79"} they change one pair: its place (1 to 8) and the new pair
{"act":"restart"} they want to start the number again
{"act":"yes"} or {"act":"no"} they answer Yaqin's question
{"act":"number"} they only say digits
{"act":"question","reply":"..."} they ask or chat. reply is one of: """ + "; ".join(f"{k} ({v})" for k, v in REPLIES.items()) + """
{"act":"unclear"} anything else, or you are not sure"""


def number_prompt(text: str, number: str, asked: str) -> list[dict]:
    """number: the digits Yaqin has now, "" if none. asked: Yaqin's last question, in English."""
    pairs = " ".join(f"{i // 2 + 1}:{number[i:i + 2]}" for i in range(0, len(number), 2)) or "nothing yet"
    return [{"role": "system", "content": NUMBER}, {"role": "user", "content": f"Number so far: {pairs}\nYaqin asked: {asked}\nCaller: {text}"}]


def check_move(move, text: str, number: str) -> dict:
    """The model's move if it can be true, else unclear: a new pair must have been heard in the sentence, and its place must exist."""
    no = {"act": "unclear"}
    if isinstance(move, str):
        try:
            move = json.loads(move)
        except ValueError:
            return no
    if not isinstance(move, dict):
        return no
    act = move.get("act")
    if act in ("restart", "yes", "no", "number", "unclear"):
        return {"act": act}
    if act == "question" and move.get("reply") in REPLIES:
        return {"act": act, "reply": move["reply"]}
    if act == "correct":
        place, new, heard = move.get("place"), move.get("new"), fix(text)
        step = 2 if len(heard) % 2 == 0 else 1
        if type(place) is int and 1 <= place <= len(number) // 2 and isinstance(new, str) and new in [heard[i:i + 2] for i in range(0, len(heard) - 1, step)]:
            old = [heard[i:i + 2] for i in (0, 2) if len(heard) == 4 and heard[i:i + 2] != new]
            mine = [number[i:i + 2] for i in range(0, len(number), 2)]
            if len(old) == 1 and mine.count(old[0]) == 1:  # they said the old pair too: code finds its place better than the model
                place = mine.index(old[0]) + 1
            return {"act": act, "place": place, "new": new}
    return no


if __name__ == "__main__":
    BAD = "4107769083016667"
    M, T = {"act": "correct", "place": 3, "new": "79"}, "سمح ليا ديك 76 راه 79"
    assert check_move(M, T, BAD) == M == check_move(json.dumps(M), T, BAD)
    assert check_move({**M, "place": 8}, T, BAD) == M and check_move({**M, "place": 8}, "لا، 79", BAD)["place"] == 8
    for bad in ({**M, "new": "78"}, {**M, "place": 9}, {**M, "place": "3"}, {**M, "place": True}, {"act": "save"}, {"act": "question", "reply": "x"}, None, "79", "{"):
        assert check_move(bad, T, BAD) == {"act": "unclear"}, bad
    assert check_move({"act": "question", "reply": "why"}, "علاش", BAD) == {"act": "question", "reply": "why"}
    assert len(set(LETTERS.values())) == len(LETTERS) == len(MEANS) and all(a in LETTERS for _, acts in MOMENTS.values() for a in acts)
    assert "3:76" in number_prompt("x", BAD, "?")[1]["content"] and "nothing yet" in number_prompt("x", "", "?")[1]["content"]
    assert "I: nobody" in call_prompt("x", "told", "p")[1]["content"] and "I: nobody" not in call_prompt("x", "yours", "p")[1]["content"]
    print("ok")
