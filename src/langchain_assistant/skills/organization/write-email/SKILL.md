---
name: write-email
description: "Draft a short, clear email from your notes and send it once you approve. Finds the recipient and purpose, asks for the address if it is missing, writes a subject and a body that leads with the main point and ends with one clear ask, in the language you wrote in. Nothing is sent until you approve, edit or reject the draft."
---

# write-email

1. Find the recipient, the purpose and any key details in the user's message. If the recipient's address is missing, ask for it before drafting.
2. Draft the email:
   - **Subject**: under 8 words, says what the email is about.
   - **Body**: greeting, the main point in the first sentence, details in 2-4 short sentences, one clear ask or next step, sign-off.
   - Match the language the user wrote in.
3. Show the draft to the user as `To`, `Subject` and `Body`.
4. Call `send_email` with the draft. The user approves, edits or rejects it before anything is sent.
5. After the tool returns, confirm in one line who it was sent to, or say it was not sent if the user rejected it.
