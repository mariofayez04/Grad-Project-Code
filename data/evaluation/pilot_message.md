# Small pilot: what to send

Send this to 5 friends who did not help build the app. Ten minutes each is enough to give real numbers.

## Message (English)

Hi! I built a meal planning app for my graduation project and I need honest feedback. It takes about 10 minutes.

1. Open https://grad-project-code.vercel.app and choose New user. Please use a nickname, not your real name, with an email and a
   password you will remember (there is no password reset). The first visit can take up to a minute while the site starts.
2. Fill in your details and tick your allergies. Write what you like or dislike in your own words.
3. Look at your plan. Mark each meal Eaten or Skipped, and press Swap a food or New meal on any you wouldn't eat.
   If you can, use it for a week and press Finish week on the Progress page.
4. On the Progress page, open "Rate this week" and answer honestly. Bad scores help me more than polite ones.
5. Fill in the attached sheet with 5 sentences, the way you'd tell an app what you can't eat, dislike or like. Please don't look at the app's examples first.

This is a student project, not medical advice. If you have a serious allergy or a health condition, please don't follow the plan. Just rate how it looks. You can delete your account afterwards from the Profile page.

Thank you!

## الرسالة (بالعربية)

أهلًا! عملت تطبيق لتخطيط الوجبات لمشروع التخرج، ومحتاج رأيك بصراحة. هياخد حوالي 10 دقايق.

1. افتح https://grad-project-code.vercel.app واختار New user. استخدم اسم مستعار، مش اسمك الحقيقي، مع إيميل وكلمة سر هتفتكرهم
   (مفيش استرجاع لكلمة السر). أول فتحة ممكن تاخد لحد دقيقة لحد ما الموقع يشتغل.
2. املأ بياناتك وعلّم على أي حساسية عندك. اكتب اللي بتحبه واللي مابتحبوش بأسلوبك.
3. شوف خطتك. علّم كل وجبة Eaten أو Skipped، ودوس Swap a food أو New meal على اللي مش هتاكلها.
   لو تقدر استخدمه أسبوع ودوس Finish week من صفحة Progress.
4. من صفحة Progress افتح "Rate this week" وجاوب بصراحة. التقييم الوحش بيفيدني أكتر من المجاملة.
5. املأ الملف المرفق بخمس جمل، زي ما هتقول لتطبيق إيه اللي مش بتقدر تاكله أو مابتحبوش أو بتحبه. من فضلك ماتبصش على أمثلة التطبيق الأول.

ده مشروع طلابي ومش نصيحة طبية. لو عندك حساسية خطيرة أو حالة صحية، ماتمشيش على الخطة، قيّم شكلها بس. وتقدر تمسح حسابك بعدها من صفحة Profile.

شكرًا!

## Files to attach and what to do afterwards

- Attach `data/evaluation/heldout_sentences.xlsx`. Put the filled sheets back together in that same file.
- The ratings and ticks are saved on the live database (Supabase). To read them, in PowerShell from the project folder:
  `$env:SUPABASE_DB_URL = "<the connection string from Vercel>"; .venv\Scripts\python.exe -m src.evaluate --pilot`
  It prints section 12 of the results (aggregated, no names) and saves comments to `pilot_comments.csv` without names.
  Then close PowerShell so the password isn't kept.
- Meal rating: send `data/evaluation/meal_rating_sheet.xlsx` to anyone qualified you know, such as a dietitian, nutrition student or doctor. Only report their job accurately.
