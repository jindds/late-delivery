# Machine Learning Engineer trial: predict late deliveries

*Version française plus bas.*

Nearly one Lagune Market order in three arrives late. The team wants to know, **at the moment an order is placed**,
whether it is likely to be late, so they can warn the customer or choose another courier. Your job: build a
classification model that predicts the `late` column.

## Files
- `deliveries_train.csv`: orders to train on, with the answer in `late` (1 = arrived late)
- `deliveries_test.csv`: orders to test on; use them only to measure your final model

**This should take you about 2 to 3 hours.**

## Steps
1. **Set up.** Python with pandas and scikit-learn (Jupyter, VS Code or Google Colab).
2. **Look at the data**: column types, how many orders are late, and how lateness changes with each column.
3. **Choose your features carefully.** Only use information you would really have **when the order is placed**. Ask
   yourself, column by column: would I know this at checkout? Explain your choices.
4. **Start with a baseline**: the simplest possible guess (for example "never late"), and say how it scores.
5. **Train one model of your choice** (logistic regression, decision tree, random forest, gradient boosting...).

   An example of what that looks like:
   ```python
   import pandas as pd
   from sklearn.linear_model import LogisticRegression
   from sklearn.metrics import f1_score

   train = pd.read_csv("deliveries_train.csv")
   test = pd.read_csv("deliveries_test.csv")

   # Only what you know the moment the order is placed.
   # delivered_date and rating happen afterwards, so using them would be cheating.
   features = ["order_weekday", "order_hour", "city", "city_tier", "category", "quantity",
               "total_weight_kg", "payment_method", "courier", "promised_days", "during_sale"]

   X_train = pd.get_dummies(train[features])
   X_test = pd.get_dummies(test[features]).reindex(columns=X_train.columns, fill_value=0)
   y_train, y_test = train["late"], test["late"]

   # Baseline: guess that no order is ever late. This prints 0.0, and that is the point:
   # guessing never catches a single late order, so anything above 0 is your model earning its keep.
   print("baseline F1:", f1_score(y_test, [0] * len(y_test), zero_division=0))

   model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
   print("model F1:", f1_score(y_test, model.predict(X_test)))

   # Which columns pushed the answer towards "late"?
   weights = pd.Series(model.coef_[0], index=X_train.columns).sort_values()
   print(weights.tail(10))
   ```
6. **Measure it properly.** Late orders are a minority, so accuracy alone can mislead. Give **one score for your
   baseline and one for your model** on the test file, so we can see whether the model beat guessing. F1 is a good choice.
7. **Explain, in two or three sentences, what makes an order late.**

## What to hand in
- A link to your notebook or repository (GitHub, Colab or Kaggle), with your two scores in it

## What we look for

You have a place in the cohort, and this trial is what confirms it. It is not an exam: **we care most about effort and follow-through**: it shows us how serious you are and
how likely you are to stay with your team until the end of the cohort. A complete, honest submission handed in on
time is worth more than a perfect one that never arrives. If something doesn't work, hand it in anyway and tell us
what you tried.

## Working with others and using AI

- **You can work with friends or other members**, and talk the problem through together. But **everyone hands in
  their own assignment**, with their own code and their own words.
- **You can ask AI tools** (ChatGPT, Gemini, Claude...) to explain an idea, an error or a library. But **write the code
  and the documentation yourself**, and make sure you understand every line. The goal is that you learn, not that a
  tool does it for you.

## Questions?

Reach out any time: ask the BuildersLab team on Discord, or reply to any BuildersLab email. Asking for help is a
good sign.

## How to hand in

Open the **Trial** page of your BuildersLab portal, find this assignment and paste your link there. There is also a
written answer box if you want to add anything. **It's due by 11:59 PM, your time, on the date shown on the Trial
page.** We review every submission and may ask for changes, so handing in early leaves you time to improve it.

---

# Essai ingénieur en apprentissage automatique : prédire les retards de livraison

Près d'une commande Lagune Market sur trois arrive en retard. L'équipe veut savoir, **au moment où la commande est passée**,
si elle risque d'être en retard, pour prévenir le client ou choisir un autre livreur. Votre mission : construire un
modèle de classification qui prédit la colonne `late`.

## Fichiers
- `deliveries_train.csv` : commandes pour l'entraînement, avec la réponse dans `late` (1 = arrivée en retard)
- `deliveries_test.csv` : commandes pour le test ; utilisez-les seulement pour mesurer votre modèle final

**Comptez environ 2 à 3 heures.**

## Étapes
1. **Préparez votre outil.** Python avec pandas et scikit-learn (Jupyter, VS Code ou Google Colab).
2. **Regardez les données** : types de colonnes, part des commandes en retard, et comment le retard varie selon chaque colonne.
3. **Choisissez vos variables avec soin.** N'utilisez que les informations que vous auriez vraiment **au moment de la commande**.
   Demandez-vous, colonne par colonne : est-ce que je le saurais au moment de payer ? Expliquez vos choix.
4. **Commencez par une base de référence** : la prédiction la plus simple (par exemple « jamais en retard »), et donnez son score.
5. **Entraînez un modèle de votre choix** (régression logistique, arbre de décision, forêt aléatoire, gradient boosting...).

   Un exemple de mise en œuvre :
   ```python
   import pandas as pd
   from sklearn.linear_model import LogisticRegression
   from sklearn.metrics import f1_score

   train = pd.read_csv("deliveries_train.csv")
   test = pd.read_csv("deliveries_test.csv")

   # Uniquement ce que vous savez au moment où la commande est passée.
   # delivered_date et rating arrivent après : les utiliser serait tricher.
   features = ["order_weekday", "order_hour", "city", "city_tier", "category", "quantity",
               "total_weight_kg", "payment_method", "courier", "promised_days", "during_sale"]

   X_train = pd.get_dummies(train[features])
   X_test = pd.get_dummies(test[features]).reindex(columns=X_train.columns, fill_value=0)
   y_train, y_test = train["late"], test["late"]

   # Base de référence : parier qu'aucune commande n'est en retard. Cela affiche 0.0, et c'est normal :
   # ce pari n'attrape aucun retard, donc tout ce qui dépasse 0 est ce que votre modèle apporte.
   print("baseline F1:", f1_score(y_test, [0] * len(y_test), zero_division=0))

   model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
   print("model F1:", f1_score(y_test, model.predict(X_test)))

   # Quelles colonnes poussent vers le retard ?
   weights = pd.Series(model.coef_[0], index=X_train.columns).sort_values()
   print(weights.tail(10))
   ```
6. **Mesurez correctement.** Les commandes en retard sont minoritaires, donc l'exactitude seule peut tromper. Donnez
   **un score pour votre base de référence et un pour votre modèle** sur le fichier de test, pour que nous voyions si
   le modèle fait mieux que deviner. Le F1 est un bon choix.
7. **Expliquez, en deux ou trois phrases, ce qui met une commande en retard.**

## À remettre
- Le lien vers votre notebook ou dépôt (GitHub, Colab ou Kaggle), avec vos deux scores dedans

## Ce que nous regardons

Vous avez une place dans la cohorte, et cet essai vient la confirmer. Ce n'est pas un examen : **ce qui compte le plus, c'est l'effort et le fait d'aller jusqu'au bout** : cela nous
montre votre sérieux et vos chances de rester avec votre équipe jusqu'à la fin de la cohorte. Un travail complet et
honnête remis à temps vaut plus qu'un travail parfait qui n'arrive jamais. Si quelque chose ne marche pas, remettez
quand même votre travail et dites-nous ce que vous avez essayé.

## Travailler avec d'autres et utiliser l'IA

- **Vous pouvez travailler avec des amis ou d'autres membres** et réfléchir ensemble au problème. Mais **chacun remet
  son propre devoir**, avec son propre code et ses propres mots.
- **Vous pouvez demander à des outils d'IA** (ChatGPT, Gemini, Claude...) d'expliquer une idée, une erreur ou une
  bibliothèque. Mais **écrivez le code et la documentation vous-même**, et assurez-vous de comprendre chaque ligne.
  Le but est que vous appreniez, pas qu'un outil le fasse à votre place.

## Des questions ?

Écrivez-nous quand vous voulez : sur Discord, à l'équipe BuildersLab, ou en répondant à n'importe quel courriel de
BuildersLab. Demander de l'aide est un bon signe.

## Comment remettre votre travail

Ouvrez la page **Essai** de votre portail BuildersLab, trouvez ce devoir et collez-y votre lien. Une zone de réponse
écrite est aussi disponible si vous voulez ajouter quelque chose. **À remettre au plus tard à 23 h 59, heure locale,
à la date indiquée sur la page Essai.** Nous examinons chaque remise et pouvons vous demander des corrections :
remettre tôt vous laisse le temps de l'améliorer.
