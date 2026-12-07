# Demo video script (TM471 Part B)

About 6 to 7 minutes. Record in your own voice, in English. Read the words in quotes, do the steps in brackets.

## Before you record

- Open https://grad-project-code.vercel.app about 2 minutes early and wait for the sign-in page. The first visit after a
  quiet spell takes 30 to 45 seconds, and you don't want that in the video.
- Use a new email for the demo account (for example a second address of yours). Pick a password of 8+ characters.
- Close other tabs and notifications. Record the browser window at 1920 x 1080 if you can (Windows: Win + Alt + R
  with Xbox Game Bar, or OBS Studio).
- Keep this script on a phone or a second screen.

## 1. Introduction (20 seconds)

"Hello, I'm Mario Fayez Sobhy, ID 23510186. This is the demo of my TM471 project, the AI Personalized Nutrition
Recommendation System, called NutriPlan AI. It is live on Vercel, with the database and sign-in on Supabase."

## 2. Registration (1 minute)

[Sign-in page. Choose New user.]

"First I create an account with an email and a password. Supabase Auth checks the password; the app never stores it in
plain text."

[Type the email and password, then the profile: age, sex, weight, height, activity level, goal "Lose weight",
4 meals a day.]

"The profile gives my calorie target. Now the part where AI is used: I write my preferences in my own words."

[In Preferences & allergies, type: I'm allergic to peanuts and shrimp. I don't like mushroms. I love chicken and rice.]

"I made a spelling mistake on purpose. I also tick Egyptian dishes: sometimes."

[Click Generate my weekly plan.]

## 3. The Plan page (1 minute 30 seconds)

"The week is ready in a few seconds."

[Point at the targets.]

"These are my daily targets: calories from the Mifflin-St Jeor formula, then protein, carbs and fat, plus fiber,
sodium, calcium and others."

[Point at What I understood from your preferences.]

"This box shows what the language model understood. Peanut and shellfish are never included. Mushroom is less often,
and the app tells me it corrected my spelling. Chicken and rice are more often. A food-name BERT model finds the foods,
and an allergen dictionary always checks the allergies too, so safety never depends on the model alone."

[Scroll to the meal cards. Open Monday.]

"Each meal shows the foods in grams with calories and macros. The grams are solved so the day hits my targets. This is
an Egyptian dish, with its ingredients listed."

## 4. Using the week (1 minute 30 seconds)

[On one meal, tick Eaten. On another, tick Skipped.]

"Every meal has Eaten and Skipped. This is the feedback the plan learns from."

[Open Swap a food on a meal. Pick one of the suggestions.]

"If I don't want one food, Swap a food suggests similar foods using sentence embeddings, and resizes the grams to keep
the calories."

[Click New meal on another meal. Choose which version to keep.]

"New meal shows a different meal next to the current one, and I keep the one I prefer. Next week learns from that
choice too."

## 5. Nutrients, shopping and the PDF (1 minute)

[Click Nutrients.]

"The Nutrients page compares my week with daily references: fiber, sodium, calcium, iron, potassium and saturated
fat, day by day."

[Click Shopping.]

"The Shopping page turns the week into a list in raw or dry amounts to buy, grouped by section, with tick boxes."

[Back on Plan, click Download plan (PDF). Open the file for 3 seconds.]

"And this is the printable week as a PDF."

## 6. Progress and finishing the week (1 minute)

[Click Progress. Log a weight.]

"On the Progress page I log my weight, and the chart compares it with the trend the plan expects."

[In the Finish the week section, open "Rate this week" and give a rating. Choose Count them as skipped for the meals I did not mark. Click Finish week and plan next week.]

"When I finish the week, I choose what to do with meals I did not mark, rate the week, and the app builds next week.
Eaten foods move my taste vector toward them, skipped foods push it away, and swapped-away foods appear less often."

[Show the new week, then the "What I learned from your previous weeks" box on Progress.]

## 7. Results and close (30 seconds)

"In the evaluation, the mean calorie error is 2.9 percent, no stated allergen was served in 1,711 food items, and in a
simulation the share of meals eaten rose by about 16 points after one week of feedback. These were simulated users, so
the next step is a pilot with real people. Thank you for watching."

[Sign out from the menu at the top right. Stop recording.]

## After recording

- Watch it once. Check your voice is clear and nothing private (other tabs, emails) is visible.
- If the video is longer than the time your tutor allows, cut part 5 down to the Nutrients page only.
- You can delete the demo account afterwards from Profile, "Delete my account".
