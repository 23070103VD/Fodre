"""
Generates the complete 101-class culinary, nutrition, dietary, and recipe database
for all 101 official ETH Zurich Food-101 classes (`data/food_database.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "food_database.json"

# Format per dish:
# label: (name, cuisine, category, serving_label, grams, prep, cook, diff, price_usd,
#         (kcal, carb, pro, fat, sugar, sodium, fiber),
#         (veg, vegan, halal, gf, df, low_carb, low_sod),
#         allergens, short_desc, ingredients[(name, amt, unit)], steps, tip, diet_note)
DISH_SPECS: Dict[str, Tuple] = {
    "apple_pie": (
        "Apple Pie", "American", "Dessert", "1 slice (~150 g)", 150, 30, 45, "Medium", 4.75,
        (360, 52, 3, 16, 26, 290, 3), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy (Butter)"],
        "Flaky golden double butter pastry filled with warm cinnamon-spiced sliced apples.",
        [("Granny Smith & Honeycrisp apples", 120, "g"), ("Butter pie crust dough", 65, "g"), ("Brown & granulated sugar", 22, "g"), ("Ground cinnamon & nutmeg", 2, "g"), ("Unsalted butter & lemon juice", 12, "g")],
        ["Toss peeled sliced apples with sugar, cinnamon, nutmeg, flour, and fresh lemon juice.", "Line a pie tin with chilled butter pastry and pile spiced apples snugly inside.", "Dot filling with butter, drape top lattice crust, crimp edges, and brush with egg wash.", "Bake at 200°C for 15 min, then reduce to 180°C for 30–35 min until bubbling and golden.", "Cool at least 1 hour before slicing so the spiced apple juices set cleanly."],
        "Mixing tart Granny Smith with sweet Honeycrisp apples balances brightness and texture.",
        "Vegetarian dessert high in added sugar and refined pastry flour."
    ),
    "baby_back_ribs": (
        "Baby Back Ribs", "American BBQ", "Main Course", "Half rack (~280 g)", 280, 20, 150, "Medium", 15.50,
        (610, 22, 42, 39, 18, 1140, 1), (False, False, False, True, True, False, False),
        ["Pork", "May contain Soy / Mustard in BBQ glaze"],
        "Slow-smoked tender pork loin ribs rubbed in paprika spices and lacquered with smoky-sweet barbecue glaze.",
        [("Pork baby back ribs", 280, "g"), ("Smoked paprika, garlic & brown sugar rub", 15, "g"), ("Hickory barbecue sauce", 45, "g"), ("Apple cider vinegar spray", 15, "ml")],
        ["Peel the thin silver membrane from the underside of the ribs and pat completely dry.", "Coat generously with smoked paprika, brown sugar, garlic powder, salt, and black pepper.", "Roast low and slow at 135°C wrapped in foil for 2 hours until fork-tender.", "Unwrap, brush liberally with barbecue sauce, and broil or grill 8–10 minutes until caramelized.", "Rest 10 minutes before slicing between the bones."],
        "Removing the back membrane lets smoke and spice rub penetrate deeply and keeps every bite tender.",
        "Pork-based dish (not Halal); barbecue glaze adds sugar and sodium."
    ),
    "baklava": (
        "Baklava", "Middle Eastern / Mediterranean", "Dessert", "2 diamond pieces (~90 g)", 90, 30, 40, "Medium", 5.25,
        (380, 44, 6, 21, 28, 150, 3), (True, False, True, False, False, False, True),
        ["Tree Nuts (Pistachio / Walnut)", "Gluten (Phyllo)", "Dairy (Butter)"],
        "Crisp paper-thin layers of buttered phyllo pastry filled with chopped pistachios and walnuts, drenched in orange-blossom honey syrup.",
        [("Phyllo pastry sheets", 45, "g"), ("Chopped pistachios & walnuts", 35, "g"), ("Clarified melted butter", 20, "g"), ("Honey, sugar, lemon & orange-blossom syrup", 35, "ml")],
        ["Simmer honey, sugar, water, lemon peel, and orange-blossom water into a fragrant syrup and chill completely.", "Layer buttered phyllo sheets in a baking tray, spreading spiced chopped nuts every 6–8 sheets.", "Score the unbaked pastry cleanly into diamonds with a sharp knife.", "Bake at 175°C for 35–40 minutes until deeply golden and crisp.", "Pour cold syrup evenly over the piping-hot baklava and rest several hours to absorb."],
        "Always pair cold syrup with hot baklava (or vice versa) so the phyllo stays shatteringly crisp.",
        "Contains tree nuts and gluten; calorie-dense sweet pastry."
    ),
    "beef_carpaccio": (
        "Beef Carpaccio", "Italian", "Appetizer", "1 plate (~150 g)", 150, 15, 0, "Easy", 13.00,
        (260, 3, 25, 17, 1, 520, 1), (False, False, True, True, False, True, False),
        ["Beef (Raw)", "Dairy (Parmesan)"],
        "Paper-thin slices of chilled raw beef tenderloin finished with extra-virgin olive oil, fresh lemon, capers, arugula, and shaved Parmesan.",
        [("Trimmed beef tenderloin (chilled)", 100, "g"), ("Baby arugula leaves", 25, "g"), ("Shaved Parmigiano-Reggiano", 18, "g"), ("Extra-virgin olive oil, lemon juice & capers", 20, "ml")],
        ["Wrap beef tenderloin tightly and chill in the freezer 30 minutes for clean razor-thin slicing.", "Slice paper-thin across the grain and arrange flat on chilled plates.", "Drizzle with extra-virgin olive oil and freshly squeezed lemon juice.", "Scatter baby arugula, briny capers, shaved Parmesan, flaky sea salt, and cracked black pepper."],
        "Source top-grade fresh tenderloin and serve immediately on chilled plates.",
        "High-protein, low-carb raw beef appetizer; not recommended for pregnant or immunocompromised diners."
    ),
    "beef_tartare": (
        "Beef Tartare", "French", "Appetizer", "1 portion (~160 g)", 160, 15, 0, "Medium", 14.00,
        (310, 6, 26, 20, 1, 610, 1), (False, False, True, True, True, True, False),
        ["Beef (Raw)", "Egg (Raw Yolk)", "Mustard", "Fish (Worcestershire)"],
        "Hand-minced raw beef tenderloin seasoned with shallots, capers, cornichons, Dijon mustard, Worcestershire sauce, and topped with a glossy egg yolk.",
        [("Hand-diced raw beef tenderloin", 120, "g"), ("Finely minced shallots, capers & cornichons", 25, "g"), ("Dijon mustard, Worcestershire & olive oil", 15, "ml"), ("Fresh raw egg yolk & parsley", 1, "pc")],
        ["Chill the beef and knife thoroughly, then hand-chop into fine even cubes (never use a food processor).", "Fold gently with minced shallots, capers, cornichons, parsley, Dijon mustard, and Worcestershire sauce.", "Taste and adjust seasoning with flaky salt, black pepper, and a dash of hot sauce.", "Pack into a chilled ring mold, crown with a fresh egg yolk, and serve with toasted crostini."],
        "Hand-chopping preserves tender texture rather than turning the beef mushy.",
        "Contains raw beef and raw egg yolk; naturally low-carb and dairy-free."
    ),
    "beet_salad": (
        "Beet Salad", "Mediterranean / Modern", "Salad / Appetizer", "1 bowl (~210 g)", 210, 15, 45, "Easy", 7.50,
        (250, 22, 7, 16, 14, 380, 5), (True, False, True, True, False, False, True),
        ["Dairy (Goat Cheese)", "Tree Nuts (Walnuts / Pecans)"],
        "Sweet oven-roasted red and golden beets tossed over peppery arugula with creamy goat cheese, toasted walnuts, and balsamic vinaigrette.",
        [("Roasted red & golden beets", 120, "g"), ("Baby arugula or mixed greens", 45, "g"), ("Crumbled goat cheese", 25, "g"), ("Toasted walnuts & balsamic vinaigrette", 25, "g")],
        ["Wrap trimmed beets in foil with olive oil and salt; roast at 200°C for 45 minutes until tender.", "Peel cooled beets and slice into wedges.", "Toss arugula lightly with balsamic-Dijon vinaigrette and arrange on a platter.", "Top with roasted beet wedges, crumbled goat cheese, and toasted walnuts."],
        "Roasting beets whole concentrates their natural sweetness without watering down the salad.",
        "Naturally gluten-free vegetarian salad rich in fiber and antioxidants."
    ),
    "beignets": (
        "Beignets", "French / New Orleans", "Dessert / Pastry", "3 beignets (~140 g)", 140, 30, 10, "Medium", 5.50,
        (430, 56, 7, 20, 22, 340, 2), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy", "Egg"],
        "Pillowy square yeast-leavened French doughnuts fried crisp and buried under a snowfall of powdered sugar.",
        [("All-purpose flour & yeast dough", 95, "g"), ("Evaporated milk, egg & butter", 35, "g"), ("Neutral frying oil (absorbed)", 15, "ml"), ("Confectioners' powdered sugar", 20, "g")],
        ["Mix warm milk, yeast, sugar, egg, butter, and flour into a soft elastic dough and proof 1 hour.", "Roll dough to 6 mm thick and cut into 6 cm squares.", "Deep-fry in 185°C oil for 2–3 minutes, turning once until puffed and golden.", "Drain briefly on paper towels and shower generously with powdered sugar while piping hot."],
        "Beignets are best eaten within minutes of frying alongside chicory coffee.",
        "Deep-fried sweet pastry high in refined carbs and sugar."
    ),
    "bibimbap": (
        "Bibimbap", "Korean", "Main Course", "1 stone bowl (~420 g)", 420, 25, 20, "Medium", 11.50,
        (560, 74, 25, 18, 9, 1080, 6), (False, False, True, False, True, False, False),
        ["Egg", "Soy", "Sesame", "Gluten (Gochujang / Soy Sauce)", "Beef"],
        "Steamed rice topped with seasoned sautéed vegetables (namul), marinated bulgogi beef, a sunny-side-up egg, and spicy-sweet gochujang chili paste.",
        [("Steamed short-grain rice", 180, "g"), ("Marinated sliced beef bulgogi", 85, "g"), ("Sautéed spinach, carrots, zucchini, mushrooms & sprouts", 120, "g"), ("Sunny-side-up egg", 1, "pc"), ("Gochujang chili paste & toasted sesame oil", 25, "g")],
        ["Blanch and season spinach and bean sprouts with garlic and sesame oil; stir-fry carrots, zucchini, and mushrooms separately.", "Sear marinated bulgogi beef quickly over high heat.", "Spoon hot rice into a heated stone bowl (dolsot) brushed with sesame oil.", "Arrange vegetables and beef neatly in color segments, crown with a fried egg, and serve with gochujang to mix."],
        "Brushing a hot stone pot with sesame oil creates crispy golden rice crust (nurungji) at the bottom.",
        "Balanced meal with fiber and protein; omit beef for a vegetarian version and check gluten-free gochujang."
    ),
    "bread_pudding": (
        "Bread Pudding", "British / American", "Dessert", "1 square (~170 g)", 170, 15, 45, "Easy", 5.50,
        (410, 56, 10, 16, 30, 390, 2), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy", "Egg"],
        "Day-old brioche cubes soaked in warm vanilla-cinnamon custard, baked golden and drizzled with rich caramel or vanilla sauce.",
        [("Cubed day-old brioche bread", 80, "g"), ("Whole milk & heavy cream", 110, "ml"), ("Egg, sugar & vanilla bean", 45, "g"), ("Raisins, butter & ground cinnamon", 20, "g")],
        ["Whisk eggs, milk, cream, sugar, vanilla, and cinnamon into a smooth custard.", "Toss cubed brioche and raisins in the custard and soak 20 minutes until saturated.", "Pour into a buttered baking dish and bake at 175°C for 40–45 minutes until puffed and set.", "Serve warm with a spoonful of caramel or crème anglaise."],
        "Slightly stale brioche absorbs custard without turning mushy.",
        "Vegetarian baked dessert high in sugar, dairy, and egg."
    ),
    "breakfast_burrito": (
        "Breakfast Burrito", "Tex-Mex", "Breakfast / Main Course", "1 large burrito (~290 g)", 290, 10, 15, "Easy", 7.50,
        (560, 52, 24, 28, 4, 1120, 6), (False, False, False, False, False, False, False),
        ["Gluten (Flour Tortilla)", "Egg", "Dairy (Cheese)", "May contain Pork (Bacon/Sausage)"],
        "Warm flour tortilla tightly rolled around fluffy scrambled eggs, crispy potatoes, melted cheddar, black beans, salsa, and breakfast sausage or bacon.",
        [("Large flour tortilla", 1, "pc"), ("Scrambled eggs", 2, "pcs"), ("Crispy diced potatoes & black beans", 90, "g"), ("Shredded cheddar cheese & salsa", 45, "g"), ("Cooked bacon or breakfast sausage", 40, "g")],
        ["Crisp diced potatoes in a skillet with paprika and garlic; warm black beans.", "Scramble eggs gently with butter until soft curds form.", "Layer eggs, potatoes, beans, cheese, meat, and salsa across the lower third of a warmed tortilla.", "Fold sides inward, roll tightly, and toast seam-side down on a hot pan for 1 minute."],
        "Lightly griddling the rolled burrito seals the seam and adds a crisp golden exterior.",
        "Filling high-protein breakfast; pork sausage/bacon versions are not Halal."
    ),
    "bruschetta": (
        "Bruschetta", "Italian", "Appetizer", "3 slices (~150 g)", 150, 10, 5, "Easy", 6.00,
        (270, 34, 6, 12, 4, 420, 3), (True, True, True, False, True, False, True),
        ["Gluten (Bread)"],
        "Char-grilled rustic sourdough bread rubbed with raw garlic and heaped with juicy diced tomatoes, fresh basil, extra-virgin olive oil, and flaky sea salt.",
        [("Sliced rustic country baguette", 75, "g"), ("Ripe Roma tomatoes, diced", 90, "g"), ("Fresh basil ribbons & garlic clove", 10, "g"), ("Extra-virgin olive oil & balsamic glaze", 15, "ml")],
        ["Seed and finely dice ripe tomatoes; toss with basil ribbons, olive oil, salt, and pepper.", "Grill or broil thick baguette slices until golden and lightly charred.", "Rub warm toasted bread gently with a cut raw garlic clove.", "Spoon tomato mixture onto the toast right before serving and drizzle with olive oil."],
        "Top the toast at the very last second so the bread stays crunchy underneath.",
        "Naturally vegan and dairy-free Mediterranean starter."
    ),
    "caesar_salad": (
        "Caesar Salad", "Italian-American", "Salad / Appetizer", "1 medium bowl (~220 g)", 220, 15, 5, "Easy", 6.50,
        (340, 16, 12, 26, 4, 680, 4), (False, False, True, False, False, True, False),
        ["Dairy", "Egg", "Fish (Anchovy)", "Gluten (Croutons)"],
        "Crisp Romaine lettuce tossed with creamy Caesar dressing (egg yolk, anchovy, lemon, olive oil), shaved Parmesan, and toasted garlic croutons.",
        [("Fresh Romaine lettuce", 150, "g"), ("Toasted garlic croutons", 35, "g"), ("Shaved Parmesan cheese", 25, "g"), ("Caesar dressing (olive oil, egg yolk, garlic, lemon, anchovy)", 45, "ml"), ("Cracked black pepper & sea salt", 2, "g")],
        ["Wash Romaine lettuce thoroughly, spin dry completely, and tear into bite-sized pieces.", "Toast cubed bread with olive oil and minced garlic until golden and crisp for croutons.", "Whisk olive oil, fresh lemon juice, Dijon mustard, minced garlic, mashed anchovy, and grated Parmesan into a creamy dressing.", "Gently toss the Romaine with two-thirds of the dressing so leaves coat evenly without bruising.", "Plate immediately, top with croutons, shaved Parmesan, and freshly cracked black pepper."],
        "Chill the washed Romaine for 15 minutes before tossing for maximum crunch; add grilled chicken breast to boost protein.",
        "Traditional Caesar dressing contains anchovies and egg yolk; omit croutons for a lower-carb, gluten-free version."
    ),
    "cannoli": (
        "Cannoli", "Italian (Sicilian)", "Dessert", "2 pastries (~130 g)", 130, 25, 15, "Hard", 5.75,
        (390, 42, 9, 21, 24, 180, 2), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy (Ricotta)", "May contain Pistachios / Chocolate"],
        "Crisp tube-shaped fried Sicilian pastry shells piped fresh with velvety sweetened ricotta cream, mini chocolate chips, and crushed pistachios.",
        [("Crisp cannoli pastry shells", 2, "pcs"), ("Drained whole-milk ricotta cheese", 90, "g"), ("Powdered sugar & orange zest", 22, "g"), ("Mini dark chocolate chips & chopped pistachios", 15, "g")],
        ["Drain whole-milk ricotta overnight in cheesecloth until thick and dry.", "Whip ricotta with powdered sugar, vanilla, and grated orange zest until silky.", "Fold in mini chocolate chips and transfer to a piping bag.", "Pipe filling into crisp pastry shells from both ends right before serving and dip ends in pistachios."],
        "Always pipe cannoli shells immediately before serving so they never turn soft.",
        "Vegetarian Sicilian dessert containing gluten and dairy."
    ),
    "caprese_salad": (
        "Caprese Salad", "Italian", "Salad / Appetizer", "1 plate (~200 g)", 200, 10, 0, "Easy", 7.00,
        (290, 8, 15, 22, 5, 340, 2), (True, False, True, True, False, True, True),
        ["Dairy (Mozzarella)"],
        "Sun-ripened heirloom tomato slices shingled with creamy fresh buffalo Mozzarella, whole basil leaves, extra-virgin olive oil, and flaky sea salt.",
        [("Ripe heirloom or vine tomatoes", 120, "g"), ("Fresh Mozzarella ball, sliced", 85, "g"), ("Fresh sweet basil leaves", 10, "g"), ("Extra-virgin olive oil & flaky sea salt", 15, "ml")],
        ["Slice ripe room-temperature tomatoes and fresh Mozzarella into even 8 mm rounds.", "Alternate overlapping slices neatly on a serving platter.", "Tuck whole fresh basil leaves between each slice.", "Drizzle generously with fruity extra-virgin olive oil, sea salt, and cracked black pepper."],
        "Serve tomatoes at room temperature—refrigeration dulls their aroma and sweetness.",
        "Naturally gluten-free, low-carb vegetarian Italian starter."
    ),
    "carrot_cake": (
        "Carrot Cake", "British / American", "Dessert", "1 frosted slice (~140 g)", 140, 25, 35, "Medium", 5.25,
        (460, 56, 6, 24, 36, 360, 3), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy (Cream Cheese)", "Egg", "Tree Nuts (Walnuts / Pecans)"],
        "Moist cinnamon-spiced cake packed with freshly grated carrots and toasted pecans, finished with tangy whipped cream cheese frosting.",
        [("Grated fresh carrots", 65, "g"), ("Flour, brown sugar, cinnamon & oil", 70, "g"), ("Egg & chopped toasted walnuts", 30, "g"), ("Cream cheese, butter & powdered sugar frosting", 45, "g")],
        ["Whisk oil, brown sugar, eggs, and vanilla; fold in flour, baking soda, cinnamon, nutmeg, grated carrots, and nuts.", "Bake at 175°C for 30–35 minutes until a skewer tests clean.", "Beat softened cream cheese, butter, vanilla, and powdered sugar into smooth tangy frosting.", "Frost the completely cooled cake and garnish with chopped walnuts."],
        "Grate carrots finely on a box grater for the tenderest crumb.",
        "Vegetarian cake containing gluten, egg, dairy, and often walnuts/pecans."
    ),
    "ceviche": (
        "Ceviche", "Peruvian / Latin American", "Appetizer / Seafood", "1 bowl (~200 g)", 200, 20, 0, "Easy", 11.50,
        (210, 12, 26, 5, 4, 590, 2), (False, False, True, True, True, True, False),
        ["Fish / Shellfish"],
        "Fresh firm white fish cured bright and tender in zesty lime juice (leche de tigre) with thinly sliced red onion, jalapeño, cilantro, and sweet corn.",
        [("Fresh sushi-grade sea bass or snapper, cubed", 130, "g"), ("Freshly squeezed lime juice", 55, "ml"), ("Thinly sliced red onion, cilantro & chili", 35, "g"), ("Boiled sweet corn & sweet potato slices", 30, "g")],
        ["Dice ultra-fresh firm white fish into 1.5 cm cubes and chill.", "Toss fish with freshly squeezed lime juice, salt, and minced chili; cure chilled 10–15 minutes until opaque outside.", "Fold in cold-rinsed red onion slices and fresh chopped cilantro.", "Serve immediately chilled with sweet corn kernels and sweet potato."],
        "Never over-cure the fish—10 to 15 minutes in lime keeps it tender rather than rubbery.",
        "High-protein, low-fat, gluten-free, and dairy-free seafood dish."
    ),
    "cheesecake": (
        "Cheesecake", "American (New York Style)", "Dessert", "1 slice (~135 g)", 135, 25, 55, "Medium", 5.75,
        (440, 36, 8, 30, 28, 370, 1), (True, False, True, False, False, False, True),
        ["Dairy (Cream Cheese)", "Gluten (Graham Crust)", "Egg"],
        "Dense, silky baked cream cheese custard set atop a buttery toasted graham cracker crust, topped with berry compote.",
        [("Full-fat cream cheese", 90, "g"), ("Graham cracker crumbs & melted butter", 35, "g"), ("Sugar, sour cream, egg & vanilla", 45, "g"), ("Fresh berry topping", 25, "g")],
        ["Press buttered graham cracker crumbs firmly into a springform pan and bake 8 minutes.", "Beat room-temperature cream cheese, sugar, sour cream, vanilla, and eggs on low speed without whipping air.", "Bake in a gentle water bath at 160°C for 50–55 minutes until edges are set and center wobbles slightly.", "Cool gradually and chill at least 6 hours before slicing."],
        "Baking in a water bath prevents cracks and creates a velvety custard texture.",
        "Rich vegetarian dessert high in dairy fat and sugar."
    ),
    "cheese_plate": (
        "Cheese Plate", "European", "Appetizer", "1 platter (~180 g)", 180, 10, 0, "Easy", 11.00,
        (490, 22, 22, 35, 11, 860, 2), (True, False, True, False, False, False, False),
        ["Dairy", "Gluten (Crackers)", "Tree Nuts"],
        "Curated artisan board featuring aged cheddar, creamy Brie, blue cheese, grapes, figs, toasted nuts, honey, and crisp crackers.",
        [("Assorted artisan cheeses (Brie, aged Cheddar, Gouda)", 100, "g"), ("Fresh grapes & sliced apple/fig", 45, "g"), ("Artisan crackers & toasted almonds", 35, "g"), ("Raw honey or fig jam", 15, "g")],
        ["Remove cheeses from the refrigerator 30–45 minutes before serving so aromas bloom.", "Arrange soft, semi-hard, and aged cheeses from mildest to strongest.", "Fill gaps with fresh fruit, toasted nuts, honey, and crisp crackers.", "Provide separate cheese knives to avoid blending flavors."],
        "Serving cheese at room temperature transforms both creaminess and flavor complexity.",
        "Vegetarian platter; omit crackers for a gluten-free, lower-carb option."
    ),
    "chicken_curry": (
        "Chicken Curry", "Indian / South Asian", "Main Course", "1 bowl (~320 g)", 320, 20, 35, "Medium", 10.50,
        (480, 24, 34, 27, 8, 860, 4), (False, False, True, True, False, False, False),
        ["Dairy (Yogurt / Cream)", "May contain Tree Nuts (Cashew)"],
        "Simmered tender chicken thighs in a fragrant spiced tomato-onion gravy infused with ginger, garlic, turmeric, cumin, garam masala, and coconut milk or yogurt.",
        [("Boneless chicken thighs, cubed", 160, "g"), ("Onions, tomatoes, ginger & garlic", 110, "g"), ("Garam masala, turmeric, cumin & coriander", 10, "g"), ("Coconut milk or plain yogurt", 60, "ml"), ("Fresh cilantro & ghee/oil", 15, "g")],
        ["Sauté finely chopped onions in oil until deeply golden brown.", "Stir in minced ginger, garlic, turmeric, cumin, and garam masala until fragrant.", "Add crushed tomatoes and cook down into a thick spiced paste.", "Simmer chicken pieces in the spiced base for 20 minutes, then finish with coconut milk or yogurt and fresh cilantro."],
        "Browning the onions thoroughly forms the deep savory backbone of authentic curry.",
        "Naturally gluten-free and Halal-friendly (verify chicken source); serve over basmati rice or naan."
    ),
    "chicken_quesadilla": (
        "Chicken Quesadilla", "Mexican / Tex-Mex", "Main Course", "1 folded quesadilla (~240 g)", 240, 10, 10, "Easy", 8.00,
        (520, 38, 31, 27, 3, 940, 3), (False, False, True, False, False, False, False),
        ["Gluten (Flour Tortilla)", "Dairy (Cheese)"],
        "Crisp griddled flour tortilla stuffed with seasoned shredded chicken, sautéed bell peppers, and gooey melted Monterey Jack and Cheddar cheese.",
        [("Large flour tortilla", 1, "pc"), ("Seasoned shredded chicken breast", 100, "g"), ("Shredded Monterey Jack & Cheddar cheese", 65, "g"), ("Sautéed bell peppers, onion & salsa", 45, "g")],
        ["Sauté sliced bell peppers and onions with cumin and chili powder.", "Lay tortilla in a lightly oiled skillet over medium heat and cover one half with cheese, chicken, and peppers.", "Fold empty half over, press gently, and toast 2–3 minutes per side until golden and bubbling.", "Slice into wedges and serve with salsa, sour cream, or guacamole."],
        "Medium heat melts the cheese completely before the tortilla over-browns.",
        "High-protein meal containing gluten and dairy."
    ),
    "chicken_wings": (
        "Chicken Wings", "American", "Appetizer / Main Course", "6 wings (~230 g)", 230, 15, 25, "Easy", 9.00,
        (510, 8, 34, 38, 4, 1180, 0), (False, False, True, True, False, True, False),
        ["Dairy (Butter in Buffalo Sauce)", "May contain Soy / Gluten in glazes"],
        "Crisp-skinned chicken wings tossed hot in tangy spicy Buffalo butter sauce and served with cool ranch or blue cheese dip and celery sticks.",
        [("Chicken wingettes & drumettes", 230, "g"), ("Baking powder, garlic powder & salt", 5, "g"), ("Cayenne hot sauce & melted butter", 35, "ml"), ("Celery sticks & ranch dip", 40, "g")],
        ["Pat wings completely dry and toss with salt and a pinch of baking powder for extra crisp skin.", "Bake at 220°C on a wire rack (or air-fry/deep-fry) until deeply golden and crackling crisp.", "Whisk cayenne hot sauce with melted unsalted butter.", "Toss piping-hot wings in the Buffalo glaze and serve immediately with celery."],
        "Drying the skin thoroughly is the #1 secret to restaurant-crisp wings.",
        "Low-carb, high-protein dish; high in sodium and fat."
    ),
    "chocolate_cake": (
        "Chocolate Cake", "European", "Dessert", "1 slice (~120 g)", 120, 25, 35, "Medium", 5.00,
        (450, 58, 6, 22, 38, 320, 4), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy", "Egg"],
        "Moist, tender cocoa sponge layered with silky dark chocolate ganache frosting.",
        [("All-purpose flour", 45, "g"), ("Unsweetened cocoa powder", 18, "g"), ("Granulated / brown sugar", 35, "g"), ("Large egg", 0.5, "pc"), ("Unsalted butter & heavy whipping cream", 30, "g"), ("65% dark chocolate", 25, "g")],
        ["Preheat oven to 175°C (350°F); sift flour, cocoa powder, baking powder, and a pinch of salt together.", "Cream softened butter and sugar until fluffy, then beat in egg and vanilla extract.", "Fold dry ingredients into the batter alternating with warm milk or brewed coffee until smooth.", "Pour into a parchment-lined pan and bake 30–35 minutes until a toothpick comes out clean.", "Pour hot cream over chopped dark chocolate, stir into a glossy ganache, and frost the cooled cake."],
        "Adding a splash of warm black coffee deepens the chocolate flavor without tasting like coffee.",
        "High in refined sugar and calories; portion control is advised for Low-Carb or blood-sugar-conscious diets."
    ),
    "chocolate_mousse": (
        "Chocolate Mousse", "French", "Dessert", "1 ramekin (~120 g)", 120, 20, 5, "Medium", 5.50,
        (340, 24, 5, 25, 19, 65, 3), (True, False, True, True, False, False, True),
        ["Dairy (Cream / Butter)", "Egg"],
        "Feather-light French dark chocolate dessert whipped with airy egg whites and softly peaked heavy cream.",
        [("70% dark chocolate", 45, "g"), ("Heavy whipping cream", 60, "ml"), ("Fresh egg (separated)", 1, "pc"), ("Fine sugar & pinch of sea salt", 15, "g")],
        ["Melt chopped dark chocolate gently over a double boiler and cool slightly.", "Whisk egg yolk into the warm chocolate until glossy.", "Whip heavy cream to soft peaks and whip egg white with sugar to glossy stiff peaks.", "Gently fold cream and meringue into the chocolate in batches and chill at least 3 hours."],
        "Fold gently with a rubber spatula to keep all the airy bubbles intact.",
        "Naturally gluten-free vegetarian dessert; classic recipes use raw whipped egg."
    ),
    "churros": (
        "Churros", "Spanish / Latin American", "Dessert / Snack", "4 sticks (~130 g)", 130, 15, 15, "Medium", 4.75,
        (420, 54, 5, 21, 22, 260, 2), (True, False, True, False, False, False, True),
        ["Gluten", "Egg", "Dairy (Butter / Chocolate Dip)"],
        "Ridged star-piped fried choux pastries rolled warm in cinnamon sugar and served with thick hot chocolate dipping sauce.",
        [("All-purpose flour", 60, "g"), ("Water, butter & egg choux dough", 70, "g"), ("Cinnamon sugar coating", 20, "g"), ("Dark chocolate dipping sauce", 30, "g")],
        ["Boil water, butter, sugar, and salt; beat in flour until a smooth ball pulls from the pan, then beat in egg.", "Pipe ridged strips through a star tip directly into 185°C oil.", "Fry 2–3 minutes until crisp and golden brown.", "Drain briefly, roll generously in cinnamon sugar, and serve with warm thick chocolate sauce."],
        "Using a large open-star piping tip creates deep ridges that fry extra crisp.",
        "Sweet fried snack containing gluten, egg, and dairy."
    ),
    "clam_chowder": (
        "Clam Chowder", "American (New England)", "Soup", "1 bowl (~300 g)", 300, 15, 30, "Medium", 8.50,
        (360, 26, 15, 22, 4, 1020, 2), (False, False, False, False, False, False, False),
        ["Shellfish (Clams)", "Dairy (Cream / Butter)", "Gluten (Flour Roux)", "May contain Pork (Bacon)"],
        "Velvety New England cream soup brimming with tender chopped clams, Yukon gold potatoes, celery, onions, thyme, and oyster crackers.",
        [("Chopped sea clams & clam juice", 130, "g"), ("Diced Yukon gold potatoes, onion & celery", 120, "g"), ("Heavy cream, butter & flour roux", 75, "g"), ("Fresh thyme, bay leaf & black pepper", 4, "g")],
        ["Sauté diced onion and celery in butter (or rendered bacon) until translucent, then stir in flour for 1 minute.", "Whisk in clam juice and simmer diced potatoes with thyme and bay leaf until tender.", "Stir in heavy cream and chopped clams on gentle heat for 3 minutes without boiling.", "Finish with cracked black pepper and oyster crackers."],
        "Add clams right at the end over low heat so they stay tender rather than chewy.",
        "Contains shellfish, dairy, gluten, and frequently salt pork or bacon."
    ),
    "club_sandwich": (
        "Club Sandwich", "American", "Main Course / Sandwich", "1 triple-decker (~260 g)", 260, 10, 5, "Easy", 8.50,
        (540, 44, 30, 27, 6, 1180, 4), (False, False, False, False, False, False, False),
        ["Gluten (Bread)", "Egg (Mayonnaise)", "May contain Pork (Bacon)", "Dairy (Cheese)"],
        "Classic triple-decker toasted sandwich stacked with sliced roasted turkey or chicken, crispy bacon, lettuce, ripe tomato, cheddar, and mayonnaise.",
        [("Toasted sandwich bread slices", 3, "slices"), ("Roasted turkey or chicken breast", 85, "g"), ("Crisp bacon strips", 25, "g"), ("Lettuce, tomato, cheddar & mayonnaise", 70, "g")],
        ["Toast three slices of bread golden and spread lightly with mayonnaise.", "Layer turkey/chicken and cheddar on the bottom slice and cap with the center toast.", "Stack crispy bacon, crisp lettuce, and seasoned tomato slices, then top with the third slice.", "Secure with cocktail picks and slice diagonally into four neat triangles."],
        "Seasoning the tomato slices with salt and black pepper elevates the whole sandwich.",
        "Classic deli sandwich; contains pork bacon unless turkey bacon is requested."
    ),
    "crab_cakes": (
        "Crab Cakes", "American (Maryland)", "Appetizer / Main Course", "2 cakes (~190 g)", 190, 15, 10, "Medium", 13.50,
        (370, 18, 25, 22, 2, 790, 1), (False, False, True, False, False, False, False),
        ["Shellfish (Crab)", "Egg", "Gluten (Breadcrumbs)", "Mustard"],
        "Pan-seared golden jumbo lump crab patties lightly bound with Old Bay seasoning, Dijon mustard, parsley, and panko, served with lemon remoulade.",
        [("Jumbo lump crab meat", 135, "g"), ("Panko breadcrumbs", 22, "g"), ("Egg, mayonnaise, Dijon & Old Bay seasoning", 30, "g"), ("Fresh parsley, lemon & butter/oil", 15, "g")],
        ["Pick over lump crab gently to remove any shell fragments without breaking the lumps.", "Whisk egg, mayonnaise, Dijon, Worcestershire, Old Bay, and parsley; gently fold in crab and panko.", "Chill formed patties 20 minutes to firm up.", "Pan-sear in butter and oil 3–4 minutes per side until deeply golden and crisp; serve with lemon."],
        "Minimal filler and chilling before searing keep the crab cakes delicate and lump-forward.",
        "Shellfish allergen warning; rich in lean seafood protein."
    ),
    "creme_brulee": (
        "Creme Brulee", "French", "Dessert", "1 ramekin (~140 g)", 140, 15, 40, "Medium", 6.00,
        (380, 26, 5, 29, 24, 70, 0), (True, False, True, True, False, False, True),
        ["Dairy (Heavy Cream)", "Egg"],
        "Silky vanilla-bean baked egg custard crowned with a glassy, freshly torched caramelized sugar crust.",
        [("Heavy whipping cream", 110, "ml"), ("Egg yolks", 2, "pcs"), ("Granulated sugar (custard + crust)", 28, "g"), ("Vanilla bean or pure vanilla extract", 2, "ml")],
        ["Steep split vanilla bean in scalded heavy cream for 15 minutes.", "Whisk egg yolks and sugar gently, then temper slowly with the warm vanilla cream.", "Bake ramekins in a hot water bath at 155°C for 35–40 minutes until edges set; chill 4+ hours.", "Sprinkle an even thin layer of sugar on top and torch until amber and glassy crisp."],
        "Wait 2 minutes after torching so the molten sugar hardens into a crackly shell.",
        "Naturally gluten-free vegetarian French dessert high in dairy cream."
    ),
    "croque_madame": (
        "Croque Madame", "French", "Breakfast / Main Course", "1 sandwich (~270 g)", 270, 10, 15, "Medium", 9.50,
        (590, 38, 31, 35, 5, 1240, 2), (False, False, False, False, False, False, False),
        ["Gluten (Bread)", "Dairy (Gruyere / Bechamel)", "Egg", "Pork (Ham)"],
        "Griddled French ham-and-Gruyère sandwich draped in velvety nutmeg béchamel, broiled bubbling golden, and crowned with a sunny-side-up egg.",
        [("Thick country bread slices", 2, "slices"), ("Sliced French jambon ham", 65, "g"), ("Grated Gruyere cheese", 55, "g"), ("Creamy nutmeg bechamel sauce", 50, "ml"), ("Fried sunny-side-up egg & Dijon", 1, "pc")],
        ["Whisk butter, flour, milk, and nutmeg into a smooth béchamel sauce.", "Spread bread with Dijon, layer ham and half the Gruyère, and griddle in butter until golden.", "Spoon béchamel over the top, scatter remaining Gruyère, and broil until blistered and bubbly.", "Crown with a runny sunny-side-up egg and serve immediately."],
        "Use authentic aged Gruyère for nutty depth and clean melting.",
        "Contains pork ham (not Halal), gluten, dairy, and egg."
    ),
    "cup_cakes": (
        "Cupcakes", "American", "Dessert", "1 frosted cupcake (~100 g)", 100, 15, 20, "Easy", 3.75,
        (340, 48, 4, 15, 34, 240, 1), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy", "Egg"],
        "Fluffy individual vanilla or cocoa sponge cakes topped with a tall swirl of whipped buttercream frosting and colorful sprinkles.",
        [("All-purpose flour & baking powder", 35, "g"), ("Sugar, butter, milk & vanilla", 40, "g"), ("Egg", 0.5, "pc"), ("Whipped buttercream frosting", 35, "g")],
        ["Cream butter and sugar until pale, beat in egg and vanilla, then alternate flour and milk.", "Fill lined muffin cups two-thirds full and bake at 175°C for 18–20 minutes.", "Cool completely on a wire rack.", "Pipe tall swirls of whipped vanilla buttercream on top."],
        "Always cool cupcakes completely before frosting so buttercream holds sharp peaks.",
        "Sweet vegetarian baked treat high in added sugar."
    ),
    "deviled_eggs": (
        "Deviled Eggs", "American / European", "Appetizer", "4 halves (~130 g)", 130, 15, 12, "Easy", 5.50,
        (250, 2, 13, 21, 1, 390, 0), (True, False, True, True, True, True, True),
        ["Egg", "Mustard"],
        "Halved hard-boiled eggs piped with whipped seasoned egg yolk filling blended with mayonnaise, Dijon mustard, vinegar, and smoked paprika.",
        [("Hard-boiled eggs", 2, "pcs"), ("Mayonnaise & Dijon mustard", 20, "g"), ("White vinegar, salt & black pepper", 3, "ml"), ("Smoked paprika & minced chives", 2, "g")],
        ["Boil eggs 10 minutes, immediately plunge into ice water, peel, and slice lengthwise.", "Scoop yolks into a bowl and mash smoothly with mayonnaise, Dijon, vinegar, salt, and pepper.", "Pipe or spoon yolk mixture generously back into the egg white hollows.", "Dust with smoked paprika and garnish with fresh chives."],
        "Starting with slightly older eggs and an ice bath makes peeling effortless.",
        "Naturally gluten-free, dairy-free, and keto/low-carb high-protein appetizer."
    ),
    "donuts": (
        "Donuts", "American", "Dessert / Snack", "1 glazed donut (~85 g)", 85, 30, 10, "Medium", 3.00,
        (320, 40, 4, 16, 20, 260, 1), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy", "Egg", "Soy (Frying Oil)"],
        "Light, airy yeast-raised ring doughnuts fried golden and dipped in glossy vanilla glaze or dark chocolate icing.",
        [("Enriched yeast flour dough", 60, "g"), ("Milk, butter & egg", 15, "g"), ("Vanilla glaze or chocolate icing", 20, "g")],
        ["Mix enriched yeast dough, proof until doubled, roll to 1.2 cm thick, and stamp rings.", "Proof cut rings 30 minutes until pillowy.", "Fry in 180°C oil 60–90 seconds per side until lightly golden.", "Dip warm rings into vanilla or chocolate glaze and let set on a rack."],
        "Maintain steady 180°C oil temperature so donuts fry airy rather than greasy.",
        "Deep-fried sweet bakery treat high in refined carbohydrates."
    ),
    "dumplings": (
        "Dumplings", "Chinese / East Asian", "Appetizer / Main Course", "6 pieces (~210 g)", 210, 30, 12, "Medium", 8.00,
        (360, 42, 16, 14, 3, 780, 2), (False, False, False, False, True, False, False),
        ["Gluten (Wrapper)", "Soy", "Sesame", "May contain Pork / Shrimp"],
        "Pleated wheat dough parcels filled with juicy ginger-scallion minced pork or shrimp and napa cabbage, steamed or boiled and served with black vinegar chili dip.",
        [("Round wheat dumpling wrappers", 6, "pcs"), ("Seasoned ground pork/chicken & napa cabbage", 120, "g"), ("Grated ginger, scallions, soy & sesame oil", 20, "g"), ("Black vinegar & chili oil dipping sauce", 20, "ml")],
        ["Salt minced napa cabbage briefly and squeeze dry so the filling stays juicy, not watery.", "Stir meat with ginger, scallions, soy sauce, and sesame oil in one direction until springy.", "Place filling in each wrapper, moisten edge, and pleat tightly closed.", "Steam 8–10 minutes or boil until floating and cooked through; serve with vinegar-chili dip."],
        "Stirring filling in one consistent direction develops a bouncy, juicy dumpling texture.",
        "Contains gluten and soy; confirm pork vs. chicken/veggie filling if observing Halal or vegetarian diets."
    ),
    "edamame": (
        "Edamame", "Japanese", "Appetizer / Side", "1 bowl (~160 g)", 160, 2, 5, "Easy", 4.50,
        (190, 15, 18, 8, 3, 410, 8), (True, True, True, True, True, True, True),
        ["Soy"],
        "Tender young green soybeans steamed in their pods and tossed warm with coarse flaky sea salt.",
        [("Fresh or frozen edamame in pods", 160, "g"), ("Coarse sea salt", 3, "g"), ("Optional togarashi chili or sesame oil", 2, "g")],
        ["Bring salted water to a rolling boil.", "Add edamame pods and simmer 4–5 minutes until crisp-tender and bright green.", "Drain thoroughly and toss warm with flaky sea salt.", "Pop tender beans out of the pods directly as a snack (discard the fibrous shells)."],
        "Do not overcook—4 to 5 minutes keeps the beans vibrantly green and snappy.",
        "Vegan, gluten-free, dairy-free plant-protein powerhouse rich in fiber."
    ),
    "eggs_benedict": (
        "Eggs Benedict", "American", "Breakfast / Brunch", "1 serving (~280 g)", 280, 10, 15, "Medium", 11.50,
        (610, 30, 27, 42, 4, 1190, 2), (False, False, False, False, False, False, False),
        ["Egg", "Dairy (Butter Hollandaise)", "Gluten (English Muffin)", "Pork (Canadian Bacon)"],
        "Toasted English muffin halves stacked with seared Canadian bacon, silky poached eggs, and rich lemon-butter Hollandaise sauce.",
        [("English muffin, split & toasted", 1, "pc"), ("Seared Canadian bacon slices", 55, "g"), ("Poached eggs", 2, "pcs"), ("Warm lemon-butter Hollandaise sauce", 60, "ml")],
        ["Whisk egg yolks and lemon juice over gentle steam, slowly drizzling melted butter into velvety Hollandaise.", "Sear Canadian bacon slices lightly and toast split English muffins.", "Poach fresh eggs in barely simmering acidulated water for 3 minutes until whites set and yolks stay runny.", "Assemble muffins, bacon, poached eggs, spoon over Hollandaise, and garnish with chives."],
        "Keep poaching water at a gentle tremble—never a rolling boil—for neat oval poached eggs.",
        "Classic rich brunch dish containing pork bacon, egg, dairy, and gluten."
    ),
    "escargots": (
        "Escargots", "French", "Appetizer", "6 snails (~140 g)", 140, 15, 12, "Medium", 12.00,
        (290, 4, 16, 23, 0, 540, 0), (False, False, False, True, False, True, False),
        ["Mollusks / Shellfish (Snails)", "Dairy (Garlic Butter)"],
        "Tender Burgundy land snails baked bubbling in sizzling parsley, shallot, and garlic compound butter, served with crusty bread for dipping.",
        [("Prepared Burgundy escargots", 6, "pcs"), ("Unsalted butter", 30, "g"), ("Minced garlic, shallot & fresh parsley", 18, "g"), ("Pinch of nutmeg, sea salt & white wine", 5, "ml")],
        ["Mash softened butter with finely minced garlic, shallots, parsley, salt, pepper, and white wine.", "Place snails into escargot dish dimples or shells and pack generously with garlic-parsley butter.", "Bake at 220°C for 10–12 minutes until the herb butter sizzles vigorously.", "Serve piping hot with crusty baguette to mop up the garlic butter."],
        "Use abundant fresh flat-leaf parsley for vibrant color and herbal freshness.",
        "Low-carb French specialty containing mollusks and rich butter."
    ),
    "falafel": (
        "Falafel", "Middle Eastern", "Main Course / Appetizer", "5 balls (~200 g)", 200, 25, 12, "Medium", 7.50,
        (380, 42, 15, 18, 4, 620, 9), (True, True, True, True, True, False, False),
        ["Sesame (Tahini)", "Legumes (Chickpeas)"],
        "Crisp golden fried chickpea fritters packed with fresh parsley, cilantro, garlic, cumin, and coriander, served with creamy tahini sauce.",
        [("Soaked uncooked dried chickpeas", 120, "g"), ("Fresh parsley, cilantro, onion & garlic", 45, "g"), ("Ground cumin, coriander & cardamom", 6, "g"), ("Tahini lemon dipping sauce", 30, "ml")],
        ["Soak dried chickpeas overnight (never use canned, which fall apart) and drain completely dry.", "Pulse chickpeas with herbs, onion, garlic, cumin, and coriander into a coarse green meal.", "Chill 30 minutes, form small patties or balls, and fry at 180°C for 3–4 minutes until deeply crisp.", "Serve hot with tahini sauce, pickles, and pita."],
        "Dried soaked chickpeas—not canned—are essential for crunchy outsides and fluffy bright-green centers.",
        "100% vegan, dairy-free, and naturally gluten-free (when made without flour filler)."
    ),
    "filet_mignon": (
        "Filet Mignon", "French / Western", "Main Course", "1 steak (~200 g)", 200, 10, 12, "Medium", 22.00,
        (430, 1, 44, 27, 0, 390, 0), (False, False, True, True, False, True, True),
        ["Beef", "Dairy (Basting Butter)"],
        "Ultra-tender center-cut beef tenderloin seared to a mahogany crust and butter-basted with thyme and roasted garlic to medium-rare perfection.",
        [("Center-cut beef tenderloin (~4 cm thick)", 200, "g"), ("Unsalted butter", 20, "g"), ("Garlic cloves & fresh thyme sprigs", 12, "g"), ("Neutral high-heat oil, sea salt & pepper", 12, "g")],
        ["Temper steak 25 minutes, pat completely dry, and season generously with coarse salt and pepper.", "Sear in a screaming-hot cast-iron skillet 2–3 minutes per side.", "Add butter, garlic, and thyme; baste continuously or finish in a 200°C oven to 54°C internal temperature.", "Rest 6–8 minutes on a warm plate before serving."],
        "An instant-read thermometer guarantees tender medium-rare results on thick tenderloin cuts.",
        "Very high protein, near-zero carb, gluten-free cut of beef."
    ),
    "fish_and_chips": (
        "Fish and Chips", "British", "Main Course", "1 platter (~340 g)", 340, 15, 18, "Medium", 11.00,
        (680, 62, 30, 34, 3, 980, 5), (False, False, True, False, True, False, False),
        ["Fish (Cod / Haddock)", "Gluten (Batter)", "Egg (Tartar Sauce)"],
        "Flaky white cod fillet encased in shatteringly crisp golden batter alongside thick-cut chips, tartar sauce, malt vinegar, and lemon.",
        [("Thick cod or haddock fillet", 160, "g"), ("Flour, baking powder & sparkling batter", 60, "g"), ("Thick-cut russet potato chips", 150, "g"), ("Tartar sauce, malt vinegar & lemon", 30, "g")],
        ["Cut russet potatoes thick, soak to remove excess starch, dry, and double-fry until crisp and fluffy inside.", "Whisk cold sparkling water (or non-alcoholic beer), flour, and baking powder into a light batter.", "Dredge dry cod in flour, dip in batter, and fry at 190°C for 5–6 minutes until golden crisp.", "Drain on a rack, season with sea salt, and serve with tartar sauce and lemon."],
        "Ice-cold sparkling batter hitting 190°C oil creates a feather-light, bubbly crust.",
        "Contains fish and gluten batter; deep-fried comfort meal."
    ),
    "foie_gras": (
        "Foie Gras", "French", "Appetizer", "1 seared lobe (~95 g)", 95, 5, 5, "Hard", 21.00,
        (420, 6, 11, 40, 4, 480, 0), (False, False, False, True, True, True, True),
        ["Duck / Goose Liver", "May be served with Brioche (Gluten)"],
        "Rich pan-seared duck liver glazed to a caramelized crust with a melt-in-the-mouth center, paired with sweet fig compote and flaky sea salt.",
        [("Grade-A foie gras slice (~2 cm thick)", 85, "g"), ("Fig jam or port reduction", 15, "g"), ("Fleur de sel & freshly cracked pepper", 2, "g")],
        ["Score the chilled foie gras surface lightly in a crosshatch pattern and season with salt and pepper.", "Sear in a dry blazing-hot skillet for 45–60 seconds per side until caramelized golden.", "Rest briefly on paper towels to drain excess rendered fat.", "Serve immediately with sweet fig compote and toasted brioche."],
        "Keep the slice very cold before hitting a dry hot pan so it browns without melting away.",
        "Luxury French dish very high in fat and cholesterol."
    ),
    "french_fries": (
        "French Fries", "Belgian / American", "Side / Snack", "1 medium serving (~150 g)", 150, 15, 15, "Easy", 3.50,
        (410, 52, 5, 20, 1, 510, 5), (True, True, True, True, True, False, False),
        ["None (verify shared fryer for Gluten/Allergens)"],
        "Crisp double-fried golden russet potato batons with fluffy steamed centers, tossed hot with fine sea salt.",
        [("Russet potatoes, cut into 8 mm batons", 200, "g"), ("Neutral frying oil (absorbed)", 18, "ml"), ("Fine sea salt", 2, "g")],
        ["Soak cut potatoes in cold water 30 minutes to rinse surface starch, then pat completely dry.", "Blanch-fry at 160°C for 5 minutes until pale and cooked through; cool completely.", "Second-fry at 190°C for 2–3 minutes until crisp and golden brown.", "Toss immediately with fine sea salt and serve hot."],
        "The two-temperature double fry is the authentic secret behind crisp exteriors that stay crunchy.",
        "Naturally vegan and gluten-free when cooked in a dedicated fryer."
    ),
    "french_onion_soup": (
        "French Onion Soup", "French", "Soup", "1 crock (~320 g)", 320, 15, 65, "Medium", 8.00,
        (380, 32, 16, 20, 11, 1290, 3), (False, False, True, False, False, False, False),
        ["Dairy (Gruyere / Butter)", "Gluten (Baguette)", "Beef Broth"],
        "Deeply caramelized sweet yellow onions simmered in rich thyme-scented beef broth, capped with toasted baguette and broiled bubbling Gruyère cheese.",
        [("Thinly sliced yellow onions", 220, "g"), ("Rich beef stock & fresh thyme", 280, "ml"), ("Toasted baguette rounds", 35, "g"), ("Grated Gruyere cheese & butter", 55, "g")],
        ["Cook sliced onions slowly in butter with a pinch of salt for 40–45 minutes until mahogany brown and jammy.", "Deglaze with splash of cider vinegar or stock, add beef broth and thyme, and simmer 20 minutes.", "Ladle into ovenproof crocks, float toasted baguette on top, and blanket with grated Gruyère.", "Broil 3–4 minutes until cheese is blistered and deeply golden."],
        "Patience during onion caramelization creates deep sweetness without needing added sugar.",
        "High in sodium; contains gluten bread, dairy cheese, and beef broth."
    ),
    "french_toast": (
        "French Toast", "French / American", "Breakfast", "2 thick slices (~210 g)", 210, 10, 10, "Easy", 7.00,
        (450, 56, 13, 19, 24, 460, 2), (True, False, True, False, False, False, True),
        ["Gluten (Bread)", "Egg", "Dairy (Milk / Butter)"],
        "Thick brioche slices soaked in cinnamon-vanilla egg custard, griddled golden in butter, and served with pure maple syrup and fresh berries.",
        [("Thick brioche or challah slices", 2, "slices"), ("Egg, whole milk, vanilla & cinnamon", 85, "g"), ("Unsalted butter for griddling", 12, "g"), ("Pure maple syrup & fresh berries", 35, "g")],
        ["Whisk eggs, milk, vanilla extract, cinnamon, and pinch of salt in a shallow dish.", "Dip thick bread slices 15–20 seconds per side until soaked through.", "Cook on a buttered griddle over medium heat 3 minutes per side until caramelized golden.", "Serve warm with maple syrup, berries, and a dusting of powdered sugar."],
        "Day-old thick brioche gives custardy interiors without turning soggy.",
        "Vegetarian sweet breakfast containing gluten, egg, and dairy."
    ),
    "fried_calamari": (
        "Fried Calamari", "Italian / Mediterranean", "Appetizer / Seafood", "1 basket (~190 g)", 190, 15, 6, "Easy", 9.50,
        (390, 32, 22, 19, 2, 740, 1), (False, False, True, False, True, False, False),
        ["Shellfish / Mollusks (Squid)", "Gluten (Flour Coating)"],
        "Tender squid rings and tentacles lightly dusted in seasoned semolina flour, flash-fried golden crisp, and served with marinara and fresh lemon.",
        [("Cleaned squid rings & tentacles", 140, "g"), ("Seasoned flour & semolina coating", 35, "g"), ("Warm tomato marinara sauce & lemon wedges", 45, "g")],
        ["Pat squid pieces completely dry and toss lightly in salted flour mixed with fine semolina.", "Shake off excess flour and flash-fry in 190°C oil for just 90 seconds until pale golden.", "Drain immediately on paper towels and season with sea salt and parsley.", "Serve crisp with fresh lemon wedges and warm marinara sauce."],
        "Keep fry time under 2 minutes—overcooking makes squid rubbery.",
        "Mollusk/shellfish allergen alert; contains wheat flour coating."
    ),
    "fried_rice": (
        "Fried Rice", "East Asian", "Main Course", "1 plate (~280 g)", 280, 10, 12, "Easy", 7.00,
        (480, 68, 15, 16, 4, 890, 3), (False, False, True, False, True, False, False),
        ["Egg", "Soy", "May contain Shellfish / Meat"],
        "Wok-tossed separated rice grains stir-fried over high heat with scrambled egg, carrots, green peas, scallions, soy sauce, and optional protein.",
        [("Day-old chilled cooked rice", 200, "g"), ("Large egg", 1, "pc"), ("Diced carrots, green peas & sweet corn", 50, "g"), ("Chopped scallions & minced garlic", 15, "g"), ("Soy sauce, oyster sauce & sesame oil", 15, "ml")],
        ["Beat the egg with a pinch of salt; quickly blanch diced carrots and green peas, then drain well.", "Stir-fry minced garlic in a screaming-hot oiled wok, pour in the egg, and scramble into light curds.", "Add chilled rice and toss briskly over high heat until every grain separates and lightly toasts.", "Fold in vegetables, season around the wok rim with soy sauce, white pepper, and sesame oil for 2–3 minutes.", "Toss in chopped scallions for 15 seconds and serve steaming hot."],
        "Day-old refrigerated rice has lower surface moisture, preventing soggy or clumpy fried rice.",
        "Regular soy sauce contains soy and wheat (gluten); high in carbohydrates and sodium."
    ),
    "frozen_yogurt": (
        "Frozen Yogurt", "American", "Dessert", "1 cup (~150 g)", 150, 10, 0, "Easy", 4.25,
        (210, 36, 6, 4, 29, 95, 1), (True, False, True, True, False, False, True),
        ["Dairy (Yogurt)"],
        "Tangy, light soft-serve cultured yogurt swirled chilled and topped with fresh fruit or crunchy granola.",
        [("Plain Greek yogurt", 115, "g"), ("Honey or fine sugar", 22, "g"), ("Pure vanilla extract & fresh berries", 30, "g")],
        ["Whisk chilled Greek yogurt, honey, and vanilla until smooth.", "Churn in an ice cream maker 15–20 minutes until soft-serve ribbons form.", "Swirl into chilled cups and garnish with fresh berries or fruit."],
        "Full-fat Greek yogurt yields a creamier, less icy frozen yogurt.",
        "Lower-fat vegetarian dessert alternative to ice cream; naturally gluten-free."
    ),
    "garlic_bread": (
        "Garlic Bread", "Italian-American", "Appetizer / Side", "3 slices (~120 g)", 120, 8, 10, "Easy", 4.00,
        (360, 42, 8, 18, 3, 560, 2), (True, False, True, False, False, False, False),
        ["Gluten (Bread)", "Dairy (Butter / Parmesan)"],
        "Crusty sliced Italian loaf generously slathered with roasted garlic herb butter and Parmesan, baked crisp at the edges and soft inside.",
        [("Sliced French or Italian loaf", 85, "g"), ("Softened unsalted butter", 25, "g"), ("Minced fresh garlic, parsley & grated Parmesan", 18, "g")],
        ["Mash softened butter with minced garlic, chopped parsley, grated Parmesan, and sea salt.", "Spread generously onto sliced bread halves.", "Bake at 200°C for 8–10 minutes (plus 1 minute broil) until golden and fragrant.", "Slice warm and serve alongside pasta or soup."],
        "Wrapping in foil for the first 5 minutes keeps the interior soft before crisping the top.",
        "Vegetarian side dish containing gluten and dairy."
    ),
    "gnocchi": (
        "Gnocchi", "Italian", "Main Course", "1 plate (~260 g)", 260, 30, 10, "Medium", 10.50,
        (460, 68, 12, 15, 5, 620, 4), (True, False, True, False, False, False, False),
        ["Gluten (Flour)", "Egg", "Dairy (Butter / Parmesan)"],
        "Pillowy hand-rolled potato dumplings boiled tender and tossed in browned sage butter or bright tomato-basil sauce with Parmigiano-Reggiano.",
        [("Baked russet potatoes, riced", 160, "g"), ("All-purpose flour & egg yolk", 55, "g"), ("Browned butter, fresh sage & Parmesan", 35, "g")],
        ["Bake whole russet potatoes until tender, peel warm, and pass through a ricer.", "Gently fold in flour, egg yolk, and salt just until a soft dough forms (never over-knead).", "Roll into ropes, cut into pillows, and boil 2–3 minutes until they float.", "Toss straight into a skillet with browned sage butter and grated Parmesan."],
        "Baking potatoes rather than boiling keeps excess moisture out so gnocchi stay cloud-light.",
        "Vegetarian Italian pasta dish containing gluten, egg, and dairy."
    ),
    "greek_salad": (
        "Greek Salad", "Greek / Mediterranean", "Salad", "1 bowl (~240 g)", 240, 12, 0, "Easy", 7.50,
        (280, 13, 8, 22, 6, 720, 4), (True, False, True, True, False, True, False),
        ["Dairy (Feta Cheese)"],
        "Chunky ripe tomatoes, crisp cucumbers, red onion, green bell pepper, Kalamata olives, and creamy Greek feta dressed in oregano and olive oil.",
        [("Ripe tomatoes & crisp English cucumber", 140, "g"), ("Greek feta cheese block", 45, "g"), ("Kalamata olives, red onion & bell pepper", 45, "g"), ("Extra-virgin olive oil, red wine vinegar & dried oregano", 20, "ml")],
        ["Cut tomatoes, cucumber, and green pepper into generous rustic chunks; slice red onion thinly.", "Combine vegetables and Kalamata olives in a wide bowl.", "Crown with a slab or large cubes of feta cheese.", "Drizzle with extra-virgin olive oil, red wine vinegar, dried Greek oregano, and sea salt."],
        "Authentic Horiatiki salad skips lettuce so crisp vegetables and briny feta shine.",
        "Naturally gluten-free, low-carb vegetarian Mediterranean salad."
    ),
    "grilled_cheese_sandwich": (
        "Grilled Cheese Sandwich", "American", "Main Course / Sandwich", "1 sandwich (~180 g)", 180, 5, 8, "Easy", 5.50,
        (490, 38, 19, 29, 4, 890, 2), (True, False, True, False, False, False, False),
        ["Gluten (Bread)", "Dairy (Cheese / Butter)"],
        "Buttery golden-toasted sourdough bread hugging a molten blend of sharp Cheddar and nutty Gruyère cheese.",
        [("Sourdough bread slices", 2, "slices"), ("Sharp Cheddar & Gruyere cheese", 65, "g"), ("Unsalted butter", 18, "g")],
        ["Butter the outer faces of two sourdough slices evenly to the crusts.", "Layer grated Cheddar and Gruyère generously between the unbuttered sides.", "Cook slowly over medium-low heat 3–4 minutes per side (covered briefly) until golden crisp and molten inside.", "Rest 1 minute, slice diagonally, and serve hot."],
        "Low-and-slow heat guarantees a gooey cheese pull without burning the crust.",
        "Vegetarian comfort food containing gluten and dairy."
    ),
    "grilled_salmon": (
        "Grilled Salmon", "International / Nordic", "Main Course / Seafood", "1 fillet (~210 g)", 210, 10, 10, "Easy", 14.50,
        (410, 2, 41, 25, 0, 380, 0), (False, False, True, True, True, True, True),
        ["Fish (Salmon)"],
        "Char-marked wild salmon fillet brushed with lemon-dill olive oil and grilled flaky and juicy inside.",
        [("Skin-on salmon fillet", 200, "g"), ("Extra-virgin olive oil & fresh lemon juice", 15, "ml"), ("Fresh dill, garlic, sea salt & black pepper", 8, "g")],
        ["Pat salmon dry and brush evenly with olive oil, minced garlic, salt, and black pepper.", "Grill over medium-high oiled grates skin-side down 5–6 minutes until skin crisps.", "Flip gently and grill 2–3 minutes more until just opaque and flaky at 52°C.", "Finish with fresh lemon juice and chopped dill."],
        "Leaving the skin on protects delicate salmon flesh from sticking and locks in moisture.",
        "Omega-3 rich, high-protein, low-carb, gluten-free, and dairy-free seafood entrée."
    ),
    "guacamole": (
        "Guacamole", "Mexican", "Appetizer / Dip", "1 bowl (~150 g)", 150, 10, 0, "Easy", 5.50,
        (240, 13, 3, 21, 2, 310, 9), (True, True, True, True, True, True, True),
        ["None (check tortilla chips for Corn/Gluten)"],
        "Chunky hand-mashed ripe Hass avocados folded with fresh lime juice, diced tomato, white onion, jalapeño, cilantro, and sea salt.",
        [("Ripe Hass avocados", 120, "g"), ("Diced tomato, white onion & jalapeno", 30, "g"), ("Fresh lime juice, cilantro & sea salt", 15, "g")],
        ["Halve ripe avocados, remove pits, and mash coarsely with a fork (keep chunky texture).", "Stir in freshly squeezed lime juice and sea salt immediately to prevent browning.", "Fold in finely diced white onion, tomato, seeded jalapeño, and chopped cilantro.", "Taste for bright acidity and serve fresh with corn tortilla chips."],
        "Press plastic wrap directly onto the surface if storing briefly to prevent oxidation.",
        "Vegan, gluten-free, dairy-free, low-carb dip rich in heart-healthy monounsaturated fats."
    ),
    "gyoza": (
        "Gyoza", "Japanese", "Appetizer", "6 pieces (~190 g)", 190, 25, 10, "Medium", 7.50,
        (350, 38, 15, 15, 3, 760, 2), (False, False, False, False, True, False, False),
        ["Gluten (Wrapper)", "Soy", "Sesame", "Pork"],
        "Japanese pan-fried potstickers crisped to a lacy golden base and steamed tender on top, stuffed with savory pork, cabbage, garlic chives, and ginger.",
        [("Thin round gyoza wrappers", 6, "pcs"), ("Ground pork, napa cabbage & garlic chives", 110, "g"), ("Grated ginger, garlic, soy & sesame oil", 15, "g"), ("Soy-rice vinegar-chili dipping sauce", 20, "ml")],
        ["Combine minced pork, squeezed cabbage, garlic chives, ginger, garlic, soy, and sesame oil.", "Fill thin wrappers and crimp neat pleats along one edge.", "Sear flat bottoms in a hot oiled skillet 2 minutes until deep golden brown.", "Add a splash of water, cover tightly 4 minutes to steam through, then uncover 1 minute to re-crisp."],
        "The sear-steam-crisp sequence creates the signature tender top and crackling skirt.",
        "Classic Japanese pork gyoza (not Halal); contains wheat gluten and soy."
    ),
    "hamburger": (
        "Hamburger", "American", "Fast Food / Main Course", "1 standard burger (~240 g)", 240, 15, 10, "Easy", 8.00,
        (540, 42, 28, 29, 9, 980, 3), (False, False, True, False, False, False, False),
        ["Gluten", "Dairy (Cheese)", "Sesame", "Beef"],
        "Toasted brioche bun stacked with a seared juicy beef patty, melted Cheddar cheese, crisp lettuce, ripe tomato, pickles, and house burger sauce.",
        [("Ground beef (80% lean / 20% fat)", 130, "g"), ("Brioche burger bun", 1, "pc"), ("Cheddar cheese slice", 1, "slice"), ("Lettuce, tomato, red onion & pickles", 50, "g"), ("Mayonnaise, ketchup & yellow mustard", 20, "g")],
        ["Shape ground beef loosely into a 1.5 cm thick patty and press a shallow dimple in the center so it cooks flat.", "Season both sides generously with salt and black pepper right before searing on cast iron (3 min per side).", "Top with Cheddar cheese during the final minute and cover briefly for 30 seconds to melt.", "Butter the cut sides of the brioche bun and toast on the skillet until lightly golden.", "Assemble with sauce, lettuce, cheesy patty, tomato, pickles, and the toasted crown bun."],
        "Avoid pressing down on the patty with a spatula while searing—it squeezes out the savory juices.",
        "High protein but also elevated saturated fat and sodium; confirm Halal-certified beef if required."
    ),
    "hot_and_sour_soup": (
        "Hot and Sour Soup", "Chinese", "Soup", "1 bowl (~300 g)", 300, 15, 15, "Easy", 6.50,
        (180, 16, 12, 7, 3, 1150, 2), (False, False, True, False, True, False, False),
        ["Soy (Tofu / Soy Sauce)", "Egg", "Sesame", "Gluten (Soy Sauce)"],
        "Silky thickened savory broth balanced with fiery white pepper and tangy black vinegar, filled with shiitake mushrooms, tofu strips, bamboo shoots, and egg ribbons.",
        [("Chicken or vegetable stock", 260, "ml"), ("Firm tofu, shiitake mushrooms & bamboo shoots", 90, "g"), ("Beaten egg (for silky ribbons)", 0.5, "pc"), ("Chinkiang black vinegar, white pepper, soy & cornstarch", 25, "ml")],
        ["Simmer julienned shiitake mushrooms, bamboo shoots, and tofu strips in stock for 5 minutes.", "Season with soy sauce, Chinkiang black vinegar, and freshly ground white pepper.", "Thicken lightly with a cornstarch slurry.", "Swirl beaten egg slowly in a thin stream to form delicate ribbons, finish with sesame oil and scallions."],
        "White pepper—not red chili—provides the authentic lingering warmth of hot and sour soup.",
        "Low-calorie, dairy-free soup; high in sodium."
    ),
    "hot_dog": (
        "Hot Dog", "American", "Fast Food / Street Food", "1 hot dog (~150 g)", 150, 5, 8, "Easy", 4.50,
        (370, 28, 13, 23, 5, 920, 1), (False, False, False, False, True, False, False),
        ["Gluten (Bun)", "May contain Pork / Beef", "Mustard"],
        "Grilled snappy frankfurter nestled in a warm steamed split bun and topped with yellow mustard, ketchup, sweet relish, and diced onions.",
        [("Grilled beef or pork frankfurter", 1, "pc"), ("Steamed hot dog bun", 1, "pc"), ("Yellow mustard, ketchup, relish & diced onion", 25, "g")],
        ["Grill or pan-sear the frankfurter 5–6 minutes, turning until lightly charred and snappy.", "Steam or lightly toast the split hot dog bun.", "Nestle frankfurter inside and top with mustard, ketchup, relish, and diced raw onion."],
        "Steaming the bun over the hot dog pan for 30 seconds gives ballpark softness.",
        "Processed meat sausage high in sodium; verify all-beef Halal certification if needed."
    ),
    "huevos_rancheros": (
        "Huevos Rancheros", "Mexican", "Breakfast / Main Course", "1 plate (~310 g)", 310, 10, 15, "Easy", 8.50,
        (460, 40, 20, 24, 6, 790, 8), (True, False, True, True, False, False, False),
        ["Egg", "Dairy (Queso Fresco)"],
        "Lightly crisped corn tortillas layered with warm refried black beans, sunny-side-up eggs, fire-roasted tomato ranchero salsa, avocado, and queso fresco.",
        [("Corn tortillas", 2, "pcs"), ("Sunny-side-up eggs", 2, "pcs"), ("Warm refried black or pinto beans", 80, "g"), ("Roasted tomato-jalapeno ranchero salsa & avocado", 90, "g"), ("Crumbled queso fresco & cilantro", 25, "g")],
        ["Simmer roasted tomatoes, onion, garlic, and jalapeño into a warm rustic ranchero salsa.", "Lightly crisp corn tortillas in oil and spread with warm refried beans.", "Top with freshly fried sunny-side-up eggs and ladle warm salsa around the edges.", "Garnish with sliced avocado, crumbled queso fresco, and cilantro."],
        "Warm the salsa before spooning so the eggs stay piping hot.",
        "Naturally gluten-free vegetarian Mexican breakfast high in fiber and protein."
    ),
    "hummus": (
        "Hummus", "Middle Eastern", "Appetizer / Dip", "1 bowl (~150 g)", 150, 10, 0, "Easy", 5.50,
        (280, 24, 9, 17, 1, 430, 6), (True, True, True, True, True, False, True),
        ["Sesame (Tahini)", "Legumes (Chickpeas)"],
        "Ultra-creamy whipped chickpea and roasted sesame tahini dip brightened with fresh lemon and garlic, finished with olive oil and smoked paprika.",
        [("Cooked tender chickpeas", 110, "g"), ("Smooth sesame tahini paste", 30, "g"), ("Fresh lemon juice, garlic & ice water", 25, "ml"), ("Extra-virgin olive oil, cumin & paprika", 15, "ml")],
        ["Whip tahini and fresh lemon juice first in a food processor until pale and fluffy.", "Add garlic, cumin, salt, and peeled/soft chickpeas, blending until velvety.", "Stream in 1–2 tablespoons ice water while blending for cloud-like smoothness.", "Swirl onto a shallow bowl, pool extra-virgin olive oil in the center, and dust with paprika."],
        "Whipping tahini with lemon and ice water first creates restaurant-level silky hummus.",
        "100% vegan, gluten-free, dairy-free Mediterranean dip."
    ),
    "ice_cream": (
        "Ice Cream", "International", "Dessert", "2 scoops (~130 g)", 130, 20, 10, "Medium", 4.50,
        (270, 32, 5, 14, 28, 105, 1), (True, False, True, True, False, False, True),
        ["Dairy", "May contain Egg / Tree Nuts"],
        "Velvety churned dairy ice cream infused with natural vanilla, cocoa, or fruit, served in scoops or waffle cones.",
        [("Heavy whipping cream", 80, "ml"), ("Whole milk", 50, "ml"), ("Granulated sugar", 25, "g"), ("Pure vanilla extract", 3, "ml"), ("Fine sea salt", 0.5, "g")],
        ["Whisk sugar and salt into cold whole milk until completely dissolved.", "Stir in heavy cream and pure vanilla extract, then chill thoroughly in the refrigerator for at least 2 hours.", "Churn in an ice cream maker for 20–25 minutes until thick and soft-serve consistency.", "Transfer to an airtight container and freeze for at least 4 hours to firm up cleanly.", "Scoop into chilled bowls and garnish with fresh berries or mint leaves."],
        "Pre-chilling serving bowls in the freezer for 10 minutes keeps scoops firm and slows melting.",
        "Typically gluten-free when served in a cup (avoid waffle cones); high in simple sugars and dairy."
    ),
    "lasagna": (
        "Lasagna", "Italian", "Main Course", "1 baked square (~300 g)", 300, 30, 50, "Medium", 11.00,
        (560, 44, 30, 29, 9, 1040, 4), (False, False, True, False, False, False, False),
        ["Gluten (Pasta)", "Dairy (Mozzarella / Ricotta / Parmesan)", "Egg", "Beef / May contain Pork"],
        "Bubbling oven-baked layers of tender pasta sheets, slow-simmered beef Bolognese ragù, creamy ricotta or béchamel, and golden melted Mozzarella.",
        [("Lasagna pasta sheets", 75, "g"), ("Slow-simmered beef tomato ragu", 130, "g"), ("Ricotta or creamy bechamel sauce", 65, "g"), ("Shredded Mozzarella & grated Parmesan", 55, "g")],
        ["Simmer ground beef, onion, garlic, crushed tomatoes, and Italian herbs into a thick ragù.", "Layer ragù, pasta sheets, ricotta/béchamel, and Mozzarella three to four times in a baking dish.", "Bake covered at 190°C for 30 minutes, then uncover 15–20 minutes until golden and bubbling.", "Rest 15 minutes before slicing so layers hold clean square edges."],
        "Resting 15 minutes out of the oven keeps lasagna slices tall instead of sliding apart.",
        "Hearty Italian bake containing gluten, dairy, and meat ragù."
    ),
    "lobster_bisque": (
        "Lobster Bisque", "French / Coastal American", "Soup / Seafood", "1 bowl (~280 g)", 280, 20, 45, "Hard", 13.50,
        (370, 14, 17, 27, 4, 960, 1), (False, False, True, False, False, True, False),
        ["Shellfish (Lobster)", "Dairy (Heavy Cream / Butter)", "Gluten (Flour Roux)"],
        "Luxurious velvety French seafood soup extracted from roasted lobster shells, tomato paste, tarragon, and heavy cream, garnished with sweet lobster meat.",
        [("Cooked lobster meat & roasted shell stock", 200, "g"), ("Heavy cream & butter", 65, "g"), ("Shallot, carrot, celery & tomato paste", 45, "g"), ("Fresh tarragon & pinch of cayenne", 3, "g")],
        ["Roast lobster shells with mirepoix and tomato paste until deeply aromatic, then simmer into rich stock.", "Strain finely, thicken gently with butter-flour roux, and enrich with heavy cream.", "Season with cayenne, tarragon, and sea salt over gentle heat.", "Ladle into warm bowls and garnish with butter-poached lobster chunks."],
        "Roasting the lobster shells releases deep caramelized shellfish flavor into the broth.",
        "Shellfish and dairy allergen warning; low-carb rich cream soup."
    ),
    "lobster_roll_sandwich": (
        "Lobster Roll", "American (New England)", "Main Course / Seafood", "1 roll (~210 g)", 210, 10, 8, "Easy", 18.50,
        (460, 32, 26, 25, 5, 780, 2), (False, False, True, False, False, False, False),
        ["Shellfish (Lobster)", "Gluten (Split-Top Bun)", "Dairy (Butter)", "Egg (Mayonnaise)"],
        "Sweet tender chunks of chilled or warm buttered Maine lobster piled high in a butter-griddled split-top brioche roll with fresh chives and lemon.",
        [("Cooked claw & knuckle lobster meat", 125, "g"), ("Split-top brioche hot dog roll", 1, "pc"), ("Melted butter or light lemon-mayonnaise", 25, "g"), ("Minced celery, fresh chives & lemon wedge", 15, "g")],
        ["Cut chilled cooked lobster meat into generous bite-sized chunks.", "Toss lightly with warm drawn butter (Connecticut style) or lemon-mayo and minced celery (Maine style).", "Butter the flat outer sides of a split-top roll and toast golden on a skillet.", "Pile lobster generously inside and top with snipped chives."],
        "Keep dressing light so the delicate sweetness of fresh lobster stays center stage.",
        "Shellfish, gluten, and dairy allergen alert."
    ),
    "macaroni_and_cheese": (
        "Macaroni and Cheese", "American / British", "Main Course / Comfort", "1 bowl (~260 g)", 260, 10, 20, "Easy", 7.50,
        (540, 52, 21, 27, 6, 940, 2), (True, False, True, False, False, False, False),
        ["Gluten (Pasta)", "Dairy (Cheese / Milk / Butter)"],
        "Al dente elbow macaroni smothered in velvety sharp Cheddar and Gruyère cheese sauce, optionally baked with golden toasted breadcrumbs.",
        [("Elbow macaroni pasta", 95, "g"), ("Sharp Cheddar & Gruyere cheese", 75, "g"), ("Whole milk, butter & flour roux", 90, "g"), ("Pinch of Dijon mustard & panko topping", 15, "g")],
        ["Boil elbow macaroni in salted water until just shy of al dente.", "Whisk butter and flour into a blond roux, add warm milk and a dab of Dijon, and simmer smooth.", "Remove from heat and stir in freshly grated Cheddar and Gruyère until silky.", "Fold in pasta and serve creamy or broil 5 minutes under buttered panko."],
        "Always grate block cheese fresh—pre-shredded bags contain anti-caking starch that makes sauce grainy.",
        "Vegetarian comfort dish containing gluten and dairy."
    ),
    "macarons": (
        "Macarons", "French", "Dessert", "3 macarons (~75 g)", 75, 40, 15, "Hard", 6.50,
        (310, 42, 5, 14, 36, 55, 2), (True, False, True, True, False, False, True),
        ["Tree Nuts (Almonds)", "Egg", "Dairy (Ganache / Buttercream)"],
        "Delicate glossy almond-meringue cookie shells with ruffled feet sandwiching silky ganache, fruit curd, or buttercream.",
        [("Superfine almond flour & powdered sugar", 45, "g"), ("Aged egg white & granulated sugar", 25, "g"), ("Chocolate ganache or fruit buttercream filling", 20, "g")],
        ["Sift almond flour and powdered sugar twice until ultra-fine.", "Whip egg whites and sugar to stiff glossy peaks, then fold almond mixture gently until batter flows like lava.", "Pipe even rounds, rest 30–45 minutes until dry to the touch, and bake at 150°C for 14 minutes.", "Sandwich cooled shells with ganache and mature chilled 24 hours for chewy perfection."],
        "Maturing filled macarons overnight in the fridge creates the iconic crisp-shell, chewy-center bite.",
        "Naturally gluten-free French confection; contains almonds, egg, and dairy."
    ),
    "miso_soup": (
        "Miso Soup", "Japanese", "Soup / Side", "1 bowl (~240 ml)", 240, 5, 8, "Easy", 3.50,
        (85, 9, 6, 3, 2, 860, 2), (False, False, True, True, True, True, False),
        ["Soy (Miso / Tofu)", "Fish (Bonito Dashi)"],
        "Restorative savory Japanese dashi broth enriched with fermented white or red miso paste, silky tofu cubes, wakame seaweed, and fresh scallions.",
        [("Kombu-bonito dashi stock", 220, "ml"), ("Fermented miso paste", 18, "g"), ("Silken tofu cubes & rehydrated wakame", 45, "g"), ("Thinly sliced scallions", 5, "g")],
        ["Bring dashi stock just to a simmer and gently warm cubed silken tofu and wakame seaweed.", "Turn off the heat completely.", "Dissolve miso paste in a ladle of warm broth and stir back into the pot (never boil miso).", "Ladle into lacquer bowls and top with fresh scallions."],
        "Never boil miso paste after adding it—boiling kills its delicate fermented aroma and probiotics.",
        "Very low-calorie, dairy-free soup; standard dashi uses bonito fish (use kombu-only for vegan)."
    ),
    "mussels": (
        "Mussels (Moules Marinieres)", "Belgian / French", "Main Course / Seafood", "1 pot (~320 g)", 320, 15, 10, "Easy", 13.50,
        (330, 14, 32, 14, 2, 740, 1), (False, False, True, True, False, True, False),
        ["Shellfish / Mollusks (Mussels)", "Dairy (Butter)"],
        "Plump black mussels steamed open in fragrant garlic, shallot, parsley, and white wine or lemon butter broth.",
        [("Fresh scrubbed black mussels", 280, "g"), ("Minced shallots, garlic & flat-leaf parsley", 30, "g"), ("Unsalted butter & lemon/white wine broth", 45, "ml")],
        ["Scrub fresh mussels under cold water, pull off beards, and discard any open shells that do not close when tapped.", "Sweat minced shallots and garlic in butter until aromatic.", "Add broth/lemon and mussels, cover tightly over high heat for 4–5 minutes until shells pop open.", "Toss with abundant chopped parsley and serve steaming in the broth (discard any unopened shells)."],
        "Shake the covered pot halfway through steaming so every mussel opens evenly.",
        "High-protein, low-carb, naturally gluten-free shellfish specialty."
    ),
    "nachos": (
        "Nachos", "Tex-Mex", "Appetizer / Snack", "1 share plate (~260 g)", 260, 10, 10, "Easy", 8.50,
        (610, 54, 19, 36, 4, 1080, 7), (True, False, True, True, False, False, False),
        ["Dairy (Cheese / Sour Cream)", "Corn"],
        "Crisp salted corn tortilla chips baked under layers of melted Cheddar and Jack cheese, seasoned black beans, pickled jalapeños, salsa, guacamole, and sour cream.",
        [("Crisp corn tortilla chips", 90, "g"), ("Shredded Cheddar & Monterey Jack cheese", 65, "g"), ("Seasoned black beans & pickled jalapenos", 55, "g"), ("Fresh salsa, guacamole & sour cream", 65, "g")],
        ["Spread corn tortilla chips in an even single layer on a sheet pan so every chip gets toppings.", "Scatter black beans and shredded cheese evenly, then bake at 200°C for 7–8 minutes until bubbling.", "Top straight from the oven with cold pico de gallo, pickled jalapeños, guacamole, and sour cream."],
        "Wide single-layer sheet-pan nachos prevent soggy, bare chips at the bottom.",
        "Naturally gluten-free corn snack; calorie- and sodium-rich."
    ),
    "omelette": (
        "Omelette", "French / International", "Breakfast", "1 three-egg omelette (~200 g)", 200, 5, 6, "Easy", 6.50,
        (340, 4, 23, 26, 2, 510, 1), (True, False, True, True, False, True, True),
        ["Egg", "Dairy (Butter / Cheese)"],
        "Tender butter-cooked folded eggs filled with sautéed mushrooms, spinach, herbs, and melted cheese.",
        [("Large eggs", 3, "pcs"), ("Unsalted butter", 12, "g"), ("Grated Gruyere or Cheddar cheese", 25, "g"), ("Sauteed mushrooms, spinach & fresh chives", 40, "g")],
        ["Whisk eggs vigorously with a pinch of salt and black pepper until completely uniform.", "Melt butter in a nonstick skillet over medium heat until foaming.", "Pour eggs in, stir briskly for 20 seconds while shaking the pan, then let set softly.", "Scatter cheese and sautéed fillings down the center, roll neatly onto a warm plate, and top with chives."],
        "Take the omelette off heat while the top is still slightly glossy—residual heat finishes cooking it tender.",
        "Vegetarian, gluten-free, high-protein, low-carb breakfast."
    ),
    "onion_rings": (
        "Onion Rings", "American", "Appetizer / Side", "6 rings (~150 g)", 150, 12, 10, "Easy", 4.75,
        (420, 48, 6, 23, 6, 610, 3), (True, False, True, False, False, False, False),
        ["Gluten (Flour / Panko)", "Dairy (Buttermilk)"],
        "Thick sweet yellow onion rings dipped in buttermilk and seasoned panko-flour batter, fried golden crisp and served with smoky dip.",
        [("Thick sweet yellow onion rings", 90, "g"), ("Flour, buttermilk & panko coating", 45, "g"), ("Neutral frying oil (absorbed)", 20, "ml")],
        ["Slice sweet onions into thick 1.2 cm rings and separate individual loops.", "Dip rings in seasoned flour, buttermilk batter, then panko breadcrumbs.", "Fry at 185°C for 2–3 minutes until crunchy and golden brown.", "Drain on a wire rack and season immediately with flaky salt."],
        "Removing the thin inner membrane of each onion ring prevents the onion from slipping out of the crust when bitten.",
        "Vegetarian fried appetizer containing gluten and buttermilk."
    ),
    "oysters": (
        "Oysters", "Coastal / French", "Appetizer / Seafood", "6 half-shell oysters (~180 g)", 180, 10, 0, "Medium", 15.00,
        (130, 7, 15, 4, 0, 390, 0), (False, False, True, True, True, True, True),
        ["Shellfish / Mollusks (Raw Oysters)"],
        "Briny fresh cold-water oysters shucked on the half shell over crushed ice, served with shallot mignonette, lemon wedges, and hot sauce.",
        [("Fresh cold-water oysters on the half shell", 6, "pcs"), ("Red wine vinegar & minced shallot mignonette", 15, "ml"), ("Fresh lemon wedges", 2, "pcs")],
        ["Scrub chilled closed oysters thoroughly and shuck carefully with an oyster knife, preserving the natural liquor.", "Release the adductor muscle cleanly and nestle shells level on a bed of crushed ice.", "Serve immediately with shallot mignonette and fresh lemon."],
        "Keep oysters ice-cold from market to table and never discard the briny shell liquor.",
        "Ultra-lean, mineral-rich, gluten-free, dairy-free raw shellfish."
    ),
    "pad_thai": (
        "Pad Thai", "Thai", "Main Course", "1 plate (~300 g)", 300, 20, 10, "Medium", 9.50,
        (510, 64, 22, 18, 15, 1050, 4), (False, False, True, True, True, False, False),
        ["Peanuts", "Shellfish (Shrimp)", "Egg", "Fish (Fish Sauce)"],
        "Stir-fried flat rice noodles coated in tangy-sweet tamarind sauce with shrimp, crispy tofu, egg, bean sprouts, garlic chives, and crushed roasted peanuts.",
        [("Dried flat rice noodles", 90, "g"), ("Peeled shrimp & cubed fried tofu", 90, "g"), ("Large egg", 1, "pc"), ("Tamarind paste, palm sugar & fish sauce", 40, "ml"), ("Bean sprouts, chives, roasted peanuts & lime", 60, "g")],
        ["Soak dried flat rice noodles in warm water for ~25 minutes until pliable but still firm, then drain.", "Whisk tamarind concentrate, palm sugar, and fish sauce into a balanced sweet-sour-savory sauce.", "Saute shallots, shrimp, and fried tofu in a hot wok; push aside and scramble the egg on the open space.", "Add drained noodles and tamarind sauce, tossing continuously over high heat until glossy and chewy.", "Cut heat, fold in bean sprouts and garlic chives, and serve with crushed peanuts, chili flakes, and lime wedges."],
        "Never boil rice noodles soft before stir-frying—they finish absorbing the tamarind sauce directly in the wok.",
        "Critical allergen alert: traditional Pad Thai contains peanuts, shrimp, and fish sauce; rice noodles are naturally gluten-free."
    ),
    "paella": (
        "Paella", "Spanish (Valencian)", "Main Course", "1 plate (~320 g)", 320, 20, 35, "Medium", 14.00,
        (510, 56, 30, 18, 4, 890, 4), (False, False, True, True, True, False, False),
        ["Shellfish (Shrimp / Mussels)", "Fish Stock"],
        "Saffron-infused Spanish Bomba rice cooked wide and shallow with smoky paprika, tomatoes, peas, chicken, shrimp, and mussels for a crisp socarrat crust.",
        [("Spanish Bomba or short-grain rice", 100, "g"), ("Shrimp, mussels & chicken pieces", 140, "g"), ("Saffron threads, smoked paprika & warm stock", 220, "ml"), ("Tomato sofrito, bell pepper, green peas & lemon", 60, "g")],
        ["Steep saffron threads in warm broth; sauté chicken and red pepper with tomato sofrito and smoked paprika in a wide paella pan.", "Stir in rice to coat, pour in saffron broth, and simmer uncovered without stirring for 15 minutes.", "Nestle shrimp, mussels, and peas into the rice and cook 5–7 minutes until liquid absorbs and bottom crisps (socarrat).", "Rest covered with a towel 5 minutes and serve with lemon wedges."],
        "Resist stirring once the broth goes in—that creates the coveted caramelized crispy socarrat bottom.",
        "Naturally gluten-free and dairy-free Spanish rice specialty; contains shellfish."
    ),
    "pancakes": (
        "Pancakes", "American", "Breakfast", "3 buttermilk pancakes (~210 g)", 210, 10, 12, "Easy", 6.50,
        (460, 68, 11, 16, 24, 680, 2), (True, False, True, False, False, False, False),
        ["Gluten (Flour)", "Dairy (Buttermilk / Butter)", "Egg"],
        "Fluffy tall buttermilk griddle cakes stacked warm with melting butter, pure maple syrup, and fresh berries.",
        [("All-purpose flour, baking powder & baking soda", 90, "g"), ("Buttermilk, egg & melted butter", 110, "g"), ("Pure maple syrup & butter pat", 35, "g")],
        ["Whisk dry ingredients together; whisk buttermilk, egg, and melted butter separately.", "Fold wet into dry gently just until combined—leave small lumps.", "Pour onto a medium-hot buttered griddle; flip when surface bubbles pop and edges look set.", "Stack warm with butter and maple syrup."],
        "Do not overmix the batter—slight lumps guarantee tender, towering pancakes.",
        "Vegetarian breakfast high in refined carbohydrates and maple sugar."
    ),
    "panna_cotta": (
        "Panna Cotta", "Italian (Piedmont)", "Dessert", "1 unmolded cup (~140 g)", 140, 10, 10, "Easy", 5.50,
        (330, 24, 4, 24, 21, 55, 0), (False, False, False, True, False, False, True),
        ["Dairy (Heavy Cream)", "Gelatin (Animal-derived)"],
        "Delicately quivering Italian cooked cream custard scented with vanilla bean and topped with tangy raspberry coulis.",
        [("Heavy cream & whole milk", 120, "ml"), ("Granulated sugar & vanilla bean", 20, "g"), ("Unflavored gelatin (bloomed)", 2, "g"), ("Raspberry berry coulis", 25, "g")],
        ["Bloom gelatin in cold water for 5 minutes.", "Heat cream, milk, sugar, and vanilla just until steaming (do not boil), then dissolve gelatin smoothly.", "Pour into ramekins and chill at least 4 hours until delicately set with a slight wobble.", "Spoon bright raspberry coulis over top and serve chilled."],
        "Use minimal gelatin so the panna cotta trembles silkily rather than turning firm like jelly.",
        "Naturally gluten-free; note standard gelatin is animal-derived (not vegetarian/Halal unless agar-agar is used)."
    ),
    "peking_duck": (
        "Peking Duck", "Chinese (Beijing)", "Main Course", "1 portion (~240 g)", 240, 45, 75, "Hard", 16.00,
        (540, 32, 32, 31, 12, 920, 2), (False, False, True, False, True, False, False),
        ["Gluten (Pancakes / Hoisin)", "Soy", "Sesame"],
        "Lacquer-glazed roast duck with shatteringly crisp amber skin and succulent meat, rolled in thin steamed pancakes with sweet hoisin sauce, cucumber, and scallions.",
        [("Crisp-skinned roast duck slices", 150, "g"), ("Thin steamed Mandarin pancakes", 4, "pcs"), ("Sweet hoisin sauce", 25, "g"), ("Julienne cucumber & scallion brushes", 40, "g")],
        ["Blanch and glaze duck skin with maltose-vinegar syrup, then air-dry chilled overnight for crispy skin.", "Roast at high-to-moderate heat until skin turns mahogany glass-crisp.", "Carve crisp skin and tender meat into thin slices.", "Spread hoisin on warm thin pancakes, add duck, cucumber, and scallions, and roll tightly."],
        "Air-drying the glazed skin overnight in the fridge is the secret to shattering crispness.",
        "Dairy-free Chinese specialty; pancakes and hoisin sauce contain gluten and soy."
    ),
    "pho": (
        "Vietnamese Pho", "Vietnamese", "Noodle Soup / Main Course", "1 large bowl (~450 g)", 450, 30, 180, "Hard", 8.50,
        (430, 54, 29, 10, 5, 1220, 2), (False, False, True, True, True, False, False),
        ["Beef", "Fish (Fish Sauce)"],
        "Clear, deeply aromatic beef bone broth simmered with charred ginger, onion, star anise, cinnamon, and cardamom over silky rice noodles, sliced beef, and fresh herbs.",
        [("Fresh flat rice noodles (banh pho)", 180, "g"), ("Thinly sliced beef sirloin / brisket", 100, "g"), ("Spiced beef bone broth (star anise, cinnamon, cardamom)", 350, "ml"), ("White onion, scallions, cilantro & Thai basil", 40, "g"), ("Fresh lime, sliced chilies & bean sprouts", 30, "g")],
        ["Char halved onion and ginger directly over flame; lightly dry-toast star anise, cinnamon, and black cardamom.", "Parboil and rinse beef bones, then gently simmer 3–4 hours with the charred aromatics and spice sachet, skimming regularly.", "Season the clear broth with salt, rock sugar, and quality fish sauce for a clean savory sweetness.", "Blanch rice noodles briefly, place in a warmed bowl, and layer raw thinly sliced beef, onions, and scallions on top.", "Ladle rolling-hot broth directly over the beef to cook it tender-rare, and serve with herbs, lime, and chili."],
        "Keep the broth at a gentle bare simmer—never a vigorous boil—to preserve crystal-clear clarity.",
        "High protein, low fat, and naturally dairy- and gluten-free (avoid wheat-based hoisin sauce); broth is high in sodium."
    ),
    "pizza": (
        "Pizza", "Italian", "Main Course", "2 medium slices (~220 g)", 220, 25, 15, "Medium", 8.00,
        (580, 62, 24, 25, 7, 1180, 4), (True, False, False, False, False, False, False),
        ["Gluten", "Dairy (Mozzarella)", "May contain Pork (Pepperoni)"],
        "Crisp oven-baked dough crust topped with San Marzano tomato sauce, bubbling melted Mozzarella, fresh basil, or pepperoni.",
        [("Bread flour pizza dough", 110, "g"), ("Crushed tomato sauce with oregano & garlic", 55, "g"), ("Shredded Mozzarella cheese", 75, "g"), ("Extra-virgin olive oil & fresh basil leaves", 15, "g"), ("Optional toppings (pepperoni / mushrooms / peppers)", 40, "g")],
        ["Knead flour, warm water, yeast, salt, and olive oil; proof dough 60–90 minutes until doubled in volume.", "Preheat oven to its highest setting (240–250°C / 475°F) with a baking stone or inverted sheet inside.", "Stretch dough into a thin round, leaving a slightly thicker outer rim for an airy crust.", "Spread a light, even coat of tomato sauce, scatter Mozzarella, and distribute toppings evenly.", "Bake 10–14 minutes until the crust blisters golden and cheese bubbles; finish with fresh basil and slice."],
        "Use a thin layer of tomato sauce so the center crust bakes crisp instead of steaming soggy.",
        "Margherita pizza is lacto-vegetarian; note that pepperoni toppings typically contain pork (not Halal)."
    ),
    "pork_chop": (
        "Pork Chop", "Western / American", "Main Course", "1 bone-in chop (~230 g)", 230, 10, 14, "Easy", 12.00,
        (440, 2, 42, 28, 1, 460, 0), (False, False, False, True, False, True, True),
        ["Pork", "Dairy (Basting Butter)"],
        "Thick bone-in pork chop seared golden and butter-basted with garlic, rosemary, and sage for a juicy tender center.",
        [("Bone-in center-cut pork chop (~2.5 cm)", 220, "g"), ("Unsalted butter", 18, "g"), ("Smashed garlic & fresh sage/rosemary", 12, "g"), ("Olive oil, sea salt & black pepper", 10, "g")],
        ["Pat pork chop dry and season generously with salt and pepper.", "Sear in a hot heavy skillet 4 minutes per side until deeply caramelized.", "Add butter, garlic, and sage; baste continuously until internal temperature reaches 63°C (145°F).", "Rest 5 minutes before serving with pan juices."],
        "Pulling pork chops at 63°C and resting keeps them remarkably juicy instead of dry.",
        "Pork dish (not Halal); high protein, low carb, and naturally gluten-free."
    ),
    "poutine": (
        "Poutine", "Canadian (Quebecois)", "Main Course / Comfort", "1 bowl (~310 g)", 310, 15, 20, "Easy", 8.50,
        (680, 68, 22, 36, 3, 1280, 5), (False, False, True, False, False, False, False),
        ["Dairy (Cheese Curds)", "Gluten (Gravy Roux)", "Beef / Chicken Gravy"],
        "Crisp golden French fries piled with squeaky fresh white cheddar cheese curds and smothered in piping-hot savory brown gravy.",
        [("Crisp double-fried russet fries", 170, "g"), ("Fresh white cheddar cheese curds", 65, "g"), ("Hot savory beef-chicken brown gravy", 90, "ml")],
        ["Whisk butter and flour into a dark roux, add rich beef and chicken stock with black pepper, and simmer thick.", "Fry russet potatoes crisp and drain well.", "Pile hot fries in a bowl, scatter room-temperature cheese curds throughout, and ladle steaming gravy over top."],
        "Room-temperature cheese curds soften gently under hot gravy without losing their signature squeak.",
        "Rich comfort dish high in calories, fat, and sodium."
    ),
    "prime_rib": (
        "Prime Rib", "American / British", "Main Course", "1 thick slice (~260 g)", 260, 15, 120, "Medium", 22.00,
        (640, 2, 48, 49, 0, 520, 0), (False, False, True, True, True, True, False),
        ["Beef"],
        "Slow-roasted standing beef rib roast encrusted in cracked pepper, garlic, and rosemary, carved rosy medium-rare with au jus and horseradish cream.",
        [("Prime beef ribeye roast slice", 250, "g"), ("Garlic, rosemary, thyme & coarse pepper crust", 10, "g"), ("Savory beef au jus & horseradish", 35, "ml")],
        ["Rub rib roast generously with garlic, herbs, salt, and cracked pepper; bring to room temperature.", "Slow-roast at 120°C until internal temp hits 52°C, rest 25 minutes, then blast at 250°C for 8 minutes for a crisp crust.", "Carve thick juicy slices and serve with warm au jus and horseradish."],
        "Reverse-searing produces edge-to-edge rosy tenderness with a deeply browned crust.",
        "High-protein, low-carb, gluten-free beef cut; rich in marbled fat."
    ),
    "pulled_pork_sandwich": (
        "Pulled Pork Sandwich", "American BBQ", "Main Course / Sandwich", "1 sandwich (~270 g)", 270, 15, 240, "Medium", 9.50,
        (560, 48, 32, 26, 18, 1140, 3), (False, False, False, False, True, False, False),
        ["Pork", "Gluten (Brioche Bun)", "Egg (Coleslaw Mayo)"],
        "Tender slow-braised smoky pulled pork shoulder tossed in tangy BBQ sauce and piled onto a toasted brioche bun with crunchy creamy coleslaw.",
        [("Slow-cooked shredded pork shoulder", 130, "g"), ("Tangy barbecue sauce", 35, "g"), ("Toasted brioche burger bun", 1, "pc"), ("Crisp shredded cabbage coleslaw & pickles", 55, "g")],
        ["Rub pork shoulder with smoked paprika, brown sugar, and garlic; slow-roast or smoke until fork-shreddable.", "Shred meat cleanly and toss with warm tangy barbecue sauce.", "Pile high on a toasted brioche bun, crown with crunchy coleslaw and dill pickles."],
        "Cold tangy coleslaw cuts through the rich smoky pork and adds crunch.",
        "Pork-based BBQ sandwich (not Halal); contains gluten bun and sweet sauce."
    ),
    "ramen": (
        "Ramen", "Japanese", "Noodle Soup / Main Course", "1 standard bowl (~480 g)", 480, 25, 60, "Hard", 11.00,
        (590, 66, 26, 24, 6, 1680, 4), (False, False, False, False, True, False, False),
        ["Gluten", "Egg", "Soy", "Pork (Chashu / Tonkotsu)"],
        "Springy alkaline wheat noodles in rich Tonkotsu or Shoyu broth topped with tender Chashu pork, marinated soft-boiled egg (Ajitama), nori, and scallions.",
        [("Fresh alkaline ramen noodles", 140, "g"), ("Rich bone broth + tare (soy / miso seasoning)", 350, "ml"), ("Sliced braised Chashu pork", 70, "g"), ("Soy-marinated soft-boiled egg (Ajitama)", 1, "pc"), ("Nori seaweed, menma bamboo shoots & scallions", 35, "g")],
        ["Boil eggs for exactly 6 min 30 sec, chill in ice water, peel, and marinate in soy-mirin sauce for at least 4 hours.", "Heat bone broth to simmering and whisk tare seasoning plus aromatic oil into the bottom of a warmed bowl.", "Cook fresh ramen noodles in boiling water for 90–120 seconds until springy, shaking off excess water well.", "Add piping-hot broth to the tare, then fold noodles neatly into the bowl.", "Arrange Chashu pork, halved jammy egg, nori sheet, bamboo shoots, and scallions on top and serve immediately."],
        "Pre-warming the ceramic ramen bowl with hot water keeps the broth steaming from first slurp to last.",
        "Very high sodium content; classic Tonkotsu broth and Chashu slices are pork-based (not Halal)."
    ),
    "ravioli": (
        "Ravioli", "Italian", "Main Course", "1 plate (~260 g)", 260, 30, 10, "Medium", 11.00,
        (480, 54, 19, 21, 6, 740, 3), (True, False, True, False, False, False, False),
        ["Gluten (Pasta)", "Egg", "Dairy (Ricotta / Parmesan)"],
        "Delicate fresh egg pasta pillows stuffed with herb ricotta and spinach, simmered gently and coated in bright tomato marinara or sage butter.",
        [("Fresh cheese & spinach ravioli", 170, "g"), ("Tomato basil marinara or sage butter", 75, "g"), ("Grated Parmigiano-Reggiano & fresh basil", 20, "g")],
        ["Boil fresh ravioli gently in salted water for 3–4 minutes until tender and floating.", "Warm marinara or browned sage butter in a wide skillet with a splash of pasta water.", "Transfer ravioli directly into the sauce, toss gently to gloss, and finish with Parmesan."],
        "Never vigorously boil filled pasta—a gentle simmer prevents ravioli from bursting open.",
        "Vegetarian Italian pasta containing gluten, egg, and dairy."
    ),
    "red_velvet_cake": (
        "Red Velvet Cake", "American (Southern)", "Dessert", "1 frosted slice (~135 g)", 135, 25, 30, "Medium", 5.25,
        (470, 60, 5, 24, 40, 350, 1), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy (Buttermilk / Cream Cheese)", "Egg"],
        "Velvety crimson mild-cocoa buttermilk sponge layered with rich, tangy whipped cream cheese frosting.",
        [("Cake flour, cocoa powder & buttermilk batter", 85, "g"), ("Egg, oil & white vinegar", 25, "g"), ("Whipped cream cheese & butter frosting", 45, "g")],
        ["Whisk dry ingredients with mild cocoa; beat oil, sugar, eggs, buttermilk, vinegar, and red coloring.", "Bake at 175°C for 28–30 minutes until springy and cool completely.", "Frost evenly between layers and exterior with tangy whipped cream cheese frosting."],
        "Buttermilk reacting with vinegar and baking soda creates the iconic tender velvet crumb.",
        "Vegetarian dessert high in added sugar and dairy."
    ),
    "risotto": (
        "Risotto", "Italian (Northern)", "Main Course", "1 bowl (~290 g)", 290, 10, 28, "Medium", 12.00,
        (490, 62, 13, 20, 3, 780, 2), (True, False, True, True, False, False, False),
        ["Dairy (Butter / Parmesan)"],
        "Luxuriously creamy Italian Arborio or Carnaroli rice coaxed slowly with hot savory broth, shallots, mushrooms, butter, and aged Parmigiano-Reggiano.",
        [("Arborio or Carnaroli risotto rice", 95, "g"), ("Hot vegetable or mushroom stock", 320, "ml"), ("Sauteed cremini/porcini mushrooms & shallot", 60, "g"), ("Cold unsalted butter & grated Parmesan", 35, "g")],
        ["Sweat minced shallot in butter, then toast Arborio rice 2 minutes until edges turn translucent.", "Ladle hot stock in one scoop at a time, stirring gently until mostly absorbed before adding the next (~18 min).", "Fold in sautéed mushrooms, remove from heat, and beat vigorously with cold butter and Parmesan (mantecatura)."],
        "Off-heat mantecatura with cold butter creates glossy wave-like creaminess without needing heavy cream.",
        "Naturally gluten-free vegetarian dish when made with vegetable stock."
    ),
    "samosa": (
        "Samosa", "Indian / South Asian", "Appetizer / Snack", "2 pastries (~150 g)", 150, 25, 18, "Medium", 5.50,
        (360, 44, 8, 17, 3, 520, 5), (True, True, True, False, True, False, False),
        ["Gluten (Pastry Shell)"],
        "Crisp triangular flaky pastry pockets filled with fragrant cumin-spiced mashed potatoes, green peas, ginger, and coriander, served with mint and tamarind chutney.",
        [("Crisp spiced flour pastry dough", 65, "g"), ("Spiced mashed potatoes & green peas", 95, "g"), ("Cumin seeds, garam masala, ginger & cilantro", 8, "g"), ("Mint-cilantro & tamarind chutneys", 25, "g")],
        ["Sauté cumin seeds, ginger, green chili, diced boiled potatoes, green peas, and garam masala; cool completely.", "Roll dough thin, shape into cones, pack with spiced filling, and seal edges with water.", "Deep-fry at 175°C for 5–6 minutes until blistered and golden crisp.", "Serve hot with cool mint chutney and tangy tamarind dip."],
        "Frying at moderate 175°C ensures a blistered flaky shell rather than a soft oily crust.",
        "Naturally vegan and dairy-free South Asian snack; contains wheat gluten."
    ),
    "sashimi": (
        "Sashimi", "Japanese", "Main Course / Seafood", "8 slices (~160 g)", 160, 15, 0, "Medium", 15.50,
        (240, 2, 34, 10, 0, 420, 0), (False, False, True, True, True, True, True),
        ["Fish (Raw Salmon / Tuna)", "Soy (Dipping Sauce)"],
        "Precision-sliced chilled sashimi-grade salmon, tuna, and yellowtail served over shredded daikon radish with pickled ginger, wasabi, and soy sauce.",
        [("Sashimi-grade salmon, tuna & hamachi", 145, "g"), ("Shredded daikon radish & shiso leaf", 25, "g"), ("Japanese soy sauce, wasabi & pickled ginger", 15, "g")],
        ["Keep certified sashimi-grade fish chilled right until slicing.", "Use a razor-sharp knife to draw clean single-stroke slices against the grain.", "Arrange over crisp shredded daikon and shiso leaf; serve with soy sauce and fresh wasabi."],
        "Pull the knife cleanly in one smooth stroke rather than sawing to keep fish surfaces mirror-smooth.",
        "Pure high-protein, low-carb, dairy-free seafood; use tamari for strict gluten-free."
    ),
    "scallops": (
        "Seared Scallops", "French / Coastal", "Main Course / Seafood", "4 large scallops (~180 g)", 180, 8, 5, "Medium", 17.50,
        (270, 8, 30, 12, 1, 560, 0), (False, False, True, True, False, True, False),
        ["Shellfish / Mollusks (Scallops)", "Dairy (Butter)"],
        "Sweet jumbo dry-packed sea scallops seared to a golden-brown crust with translucent tender centers, finished in lemon-herb browned butter.",
        [("Dry-packed jumbo sea scallops", 160, "g"), ("High-heat oil & unsalted butter", 18, "g"), ("Fresh lemon juice, parsley & sea salt", 10, "g")],
        ["Remove tough side muscles, pat scallops bone-dry with paper towels, and season right before cooking.", "Sear in a blazing-hot oiled skillet undisturbed for 90 seconds until deeply caramelized.", "Flip, add butter and lemon juice, baste 45 seconds, and plate immediately."],
        "Dry-packed scallops seared completely dry develop a sweet golden crust instead of steaming.",
        "High-protein, low-carb, naturally gluten-free shellfish delicacy."
    ),
    "seaweed_salad": (
        "Seaweed Salad", "Japanese", "Salad / Side", "1 small bowl (~130 g)", 130, 10, 0, "Easy", 4.75,
        (130, 16, 3, 6, 9, 680, 3), (True, True, True, False, True, True, False),
        ["Sesame", "Soy", "Gluten (Soy Sauce)"],
        "Crisp vibrant green wakame seaweed strands marinated in tangy rice vinegar, toasted sesame oil, soy sauce, ginger, and toasted sesame seeds.",
        [("Rehydrated wakame seaweed", 100, "g"), ("Rice vinegar, soy sauce, sugar & sesame oil", 25, "ml"), ("Toasted sesame seeds & chili flakes", 6, "g")],
        ["Soak dried wakame in cold water 5 minutes until tender and bright green, then squeeze dry.", "Whisk rice vinegar, soy sauce, toasted sesame oil, grated ginger, and a touch of sugar.", "Toss chilled seaweed with dressing and shower with toasted sesame seeds."],
        "Chilling the dressed salad 15 minutes lets the sesame-ginger marinade infuse completely.",
        "Light vegan, dairy-free appetizer rich in iodine and minerals."
    ),
    "shrimp_and_grits": (
        "Shrimp and Grits", "American (Southern)", "Main Course / Seafood", "1 bowl (~310 g)", 310, 15, 25, "Medium", 13.50,
        (540, 44, 29, 27, 3, 1040, 3), (False, False, False, True, False, False, False),
        ["Shellfish (Shrimp)", "Dairy (Cheddar / Butter / Cream)", "May contain Pork (Bacon/Andouille)"],
        "Creamy stone-ground Cheddar cheese grits topped with garlicky Cajun-spiced sautéed shrimp, smoky bacon or sausage, lemon, and scallions.",
        [("Stone-ground corn grits", 65, "g"), ("Peeled large shrimp", 125, "g"), ("Sharp Cheddar, butter & cream", 55, "g"), ("Cajun spice, garlic, lemon & scallions", 25, "g")],
        ["Simmer stone-ground grits slowly in stock/water 20 minutes, then fold in butter and sharp Cheddar until velvety.", "Sear Cajun-seasoned shrimp quickly with garlic and butter (2 minutes per side) until pink and curled.", "Deglaze skillet with lemon juice and stock, then spoon spicy shrimp and pan sauce over hot cheesy grits."],
        "Cook shrimp just until they curl into a 'C' shape—overcooked 'O' shrimp turn tough.",
        "Naturally gluten-free corn-based Southern classic; contains shellfish, dairy, and often pork bacon."
    ),
    "spaghetti_bolognese": (
        "Spaghetti Bolognese", "Italian", "Main Course", "1 plate (~340 g)", 340, 15, 45, "Easy", 10.50,
        (560, 66, 28, 20, 9, 840, 5), (False, False, True, False, False, False, False),
        ["Gluten (Pasta)", "Beef", "Dairy (Parmesan)"],
        "Al dente spaghetti tossed in hearty slow-simmered minced beef, soffritto vegetables, and crushed tomato ragù finished with grated Parmigiano-Reggiano.",
        [("Dry spaghetti pasta", 100, "g"), ("Ground beef & diced carrot/celery/onion soffritto", 140, "g"), ("Crushed San Marzano tomatoes & garlic", 120, "g"), ("Grated Parmigiano-Reggiano & olive oil", 20, "g")],
        ["Sauté finely diced onion, carrot, and celery in olive oil until sweet, then brown ground beef.", "Add garlic, tomato paste, crushed tomatoes, and herbs; simmer gently 30–40 minutes.", "Boil spaghetti al dente, toss directly into the ragù with a splash of pasta water, and finish with Parmesan."],
        "Finishing pasta in the sauce with starchy pasta water makes the ragù cling to every strand.",
        "Hearty Italian classic containing gluten pasta and beef."
    ),
    "spaghetti_carbonara": (
        "Spaghetti Carbonara", "Italian (Roman)", "Main Course", "1 plate (~300 g)", 300, 10, 15, "Medium", 11.50,
        (610, 62, 26, 28, 3, 980, 3), (False, False, False, False, False, False, False),
        ["Gluten (Pasta)", "Egg", "Dairy (Pecorino Romano)", "Pork (Guanciale / Pancetta)"],
        "Authentic Roman spaghetti coated in a silky emulsion of egg yolks, aged Pecorino Romano, crispy cured guanciale, and generous cracked black pepper.",
        [("Dry spaghetti pasta", 100, "g"), ("Crisped guanciale or pancetta", 50, "g"), ("Egg yolks & whole egg", 2, "pcs"), ("Finely grated Pecorino Romano & cracked black pepper", 40, "g")],
        ["Render diced guanciale slowly in a skillet until crisp and golden; turn off heat.", "Whisk egg yolks, grated Pecorino, and plenty of coarse black pepper into a thick paste.", "Toss piping-hot al dente spaghetti with guanciale fat, then off heat quickly toss with egg-cheese paste and splashes of hot pasta water until glossy."],
        "Always mix the egg-cheese sauce off direct flame so it emulsifies silky instead of scrambling.",
        "Contains pork guanciale/pancetta (not Halal), gluten, egg, and Pecorino cheese."
    ),
    "spring_rolls": (
        "Spring Rolls", "East / Southeast Asian", "Appetizer", "3 rolls (~160 g)", 160, 20, 10, "Easy", 6.50,
        (290, 36, 9, 12, 5, 580, 3), (True, True, True, False, True, False, False),
        ["Gluten (Wheat Wrapper)", "Soy", "May contain Shrimp / Pork"],
        "Crisp golden-fried thin pastry rolls stuffed with julienned cabbage, carrots, glass noodles, wood-ear mushrooms, and aromatics, served with sweet chili sauce.",
        [("Thin spring roll pastry wrappers", 3, "pcs"), ("Shredded cabbage, carrots, glass noodles & mushrooms", 110, "g"), ("Garlic, ginger, soy & sesame oil", 15, "g"), ("Sweet chili dipping sauce", 25, "ml")],
        ["Quickly stir-fry shredded vegetables, soaked glass noodles, garlic, and soy sauce; cool and drain thoroughly.", "Spoon filling onto wrappers, fold sides inward, roll tightly, and seal edge with flour-water paste.", "Fry at 185°C for 3–4 minutes until golden and blistered crisp.", "Drain upright on a rack and serve with sweet chili sauce."],
        "Draining the cooked filling completely prevents steam from bursting the crisp wrapper.",
        "Vegetable spring rolls are vegan and dairy-free; confirm whether meat or shrimp is included."
    ),
    "steak": (
        "Steak", "Western", "Main Course / High Protein", "1 portion (~220 g)", 220, 10, 10, "Medium", 16.50,
        (490, 2, 46, 32, 0, 420, 0), (False, False, True, True, False, True, True),
        ["Beef", "Dairy (Basting Butter)"],
        "Cast-iron seared ribeye or strip steak cooked medium-rare and basted with nutty browned butter, smashed garlic, and fresh rosemary.",
        [("Ribeye or sirloin beef steak (~2.5 cm thick)", 220, "g"), ("Unsalted butter", 20, "g"), ("Smashed garlic cloves & rosemary sprigs", 15, "g"), ("High-smoke-point neutral oil", 10, "ml"), ("Coarse sea salt & cracked black pepper", 4, "g")],
        ["Temper steak at room temperature for 25 minutes, pat completely dry with paper towels, and season generously.", "Heat a cast-iron skillet until lightly smoking, add oil, and sear the steak 2.5–3 minutes per side for a deep crust.", "Reduce heat to medium, add butter, garlic, and rosemary, and tilt the pan to baste the steak continuously for 1 minute.", "Transfer to a wooden board and rest 5–7 minutes so internal juices redistribute evenly.", "Slice against the grain and spoon herb butter lightly over the slices."],
        "Resting for at least 5 minutes is essential—cutting immediately causes flavorful juices to run out onto the board.",
        "Very high protein and virtually zero carb (ideal for Low-Carb/Keto); verify Halal beef certification if required."
    ),
    "strawberry_shortcake": (
        "Strawberry Shortcake", "American / Japanese", "Dessert", "1 slice (~150 g)", 150, 20, 25, "Easy", 5.25,
        (370, 46, 5, 19, 26, 260, 2), (True, False, True, False, False, False, True),
        ["Gluten", "Dairy (Whipped Cream)", "Egg"],
        "Tender butter biscuit or airy sponge cake layered with sweet macerated fresh strawberries and clouds of vanilla Chantilly whipped cream.",
        [("Fresh sliced strawberries & sugar", 80, "g"), ("Tender sponge cake or biscuit", 65, "g"), ("Freshly whipped vanilla heavy cream", 50, "g")],
        ["Toss sliced strawberries with a spoonful of sugar and let sit 20 minutes to release ruby juices.", "Whip chilled heavy cream, powdered sugar, and vanilla to soft billowing peaks.", "Split warm shortcake or sponge, pile high with juicy berries and whipped cream, and crown with the top layer."],
        "Macerating berries briefly creates a natural strawberry syrup that lightly soaks the cake.",
        "Light vegetarian berry dessert containing gluten, dairy, and egg."
    ),
    "sushi": (
        "Sushi", "Japanese", "Main Course / Seafood", "8 pieces (~220 g)", 220, 30, 20, "Medium", 12.00,
        (350, 52, 18, 7, 8, 760, 3), (False, False, True, False, True, False, False),
        ["Fish / Shellfish", "Soy (Soy Sauce)", "Sesame"],
        "Seasoned Japanese vinegared short-grain rice paired with fresh sashimi-grade salmon, tuna, avocado, cucumber, and crisp nori, served with soy sauce and wasabi.",
        [("Cooked Japanese short-grain rice", 130, "g"), ("Rice vinegar, sugar & salt seasoning", 20, "ml"), ("Sashimi-grade salmon or tuna slices", 70, "g"), ("Nori sheet, cucumber strips & ripe avocado", 30, "g"), ("Soy sauce, pickled ginger & wasabi", 15, "g")],
        ["Gently fold rice vinegar seasoning into warm cooked short-grain rice while fanning to cool to room temperature.", "Lay a nori sheet on a bamboo mat and spread an even, thin layer of sushi rice, leaving a 2 cm top border.", "Arrange salmon, cucumber, and avocado strips across the center and roll firmly using the bamboo mat.", "Moisten a sharp chef's knife and slice the roll cleanly into 8 even pieces.", "Plate with Japanese soy sauce, pickled ginger, and a dab of wasabi."],
        "Always source verified sashimi-grade fish kept strictly chilled for safe raw consumption.",
        "Rich in Omega-3 fatty acids and low in saturated fat; note raw fish allergy risk and wheat/mirin in soy sauce or rice seasoning."
    ),
    "tacos": (
        "Tacos", "Mexican", "Main Course / Street Food", "2 street tacos (~230 g)", 230, 15, 12, "Easy", 7.50,
        (420, 38, 23, 20, 4, 780, 5), (False, False, True, True, False, False, False),
        ["Dairy (Cheese / Sour Cream)", "May contain Gluten if flour tortillas are used"],
        "Warm toasted corn tortillas filled with spiced beef or chicken, bright tomato-cilantro salsa, red onion, queso or guacamole, and fresh lime juice.",
        [("Soft corn tortillas", 2, "pcs"), ("Spiced ground beef or chicken (cumin, paprika, garlic)", 110, "g"), ("Diced tomatoes, red onion & fresh cilantro salsa", 60, "g"), ("Shredded cheese or fresh guacamole", 30, "g"), ("Fresh lime wedges & hot salsa", 15, "g")],
        ["Toss diced tomato, finely chopped red onion, cilantro, lime juice, and salt into a crisp pico de gallo salsa.", "Brown seasoned meat with ground cumin, smoked paprika, garlic powder, and black pepper over medium-high heat.", "Dry-toast corn tortillas on a hot griddle for 30 seconds per side until pliable and lightly charred.", "Spoon hot filling down the center of each tortilla and top with fresh salsa and cheese or guacamole.", "Squeeze fresh lime juice over top and serve immediately."],
        "Warming corn tortillas right before filling makes them fragrant and prevents cracking when folded.",
        "100% corn tortillas are naturally gluten-free; verify meat filling (beef, chicken, or pork) if observing Halal."
    ),
    "takoyaki": (
        "Takoyaki", "Japanese (Osaka)", "Appetizer / Street Food", "6 balls (~180 g)", 180, 15, 15, "Medium", 7.00,
        (360, 42, 13, 15, 6, 890, 2), (False, False, True, False, True, False, False),
        ["Shellfish / Mollusks (Octopus)", "Gluten (Batter)", "Egg", "Fish (Bonito Flakes)", "Soy"],
        "Crisp-outside, molten-inside Osaka griddled savory batter spheres filled with tender diced octopus, pickled ginger, and scallions, drizzled with takoyaki sauce, Kewpie mayo, and dancing bonito flakes.",
        [("Dashi-flavored flour & egg batter", 110, "g"), ("Diced boiled octopus", 50, "g"), ("Scallions, pickled red ginger & tenkasu crumbs", 25, "g"), ("Takoyaki sauce, Japanese mayo, aonori & bonito flakes", 25, "g")],
        ["Heat a well-oiled takoyaki pan and fill molds generously with thin dashi batter.", "Drop diced octopus, scallions, pickled ginger, and tempura crumbs into each well.", "As edges crisp, rotate balls 90 degrees repeatedly with skewers until evenly round and golden brown.", "Brush with savory takoyaki sauce, zigzag Kewpie mayo, and shower with aonori and bonito flakes."],
        "Wait 2 minutes before biting—the molten dashi center stays piping hot!",
        "Contains octopus (mollusks), wheat gluten, egg, and bonito fish flakes."
    ),
    "tiramisu": (
        "Tiramisu", "Italian", "Dessert", "1 square (~150 g)", 150, 25, 0, "Easy", 6.00,
        (420, 38, 7, 26, 24, 120, 1), (True, False, True, False, False, False, True),
        ["Dairy (Mascarpone)", "Egg", "Gluten (Ladyfingers)", "Caffeine (Espresso)"],
        "Classic no-bake Italian layered dessert of espresso-dipped Savoiardi ladyfingers nestled in airy whipped mascarpone sabayon and dusted with bitter cocoa.",
        [("Savoiardi ladyfinger biscuits", 45, "g"), ("Chilled Italian mascarpone cheese", 75, "g"), ("Egg yolk, sugar & whipped cream", 45, "g"), ("Freshly brewed cooled espresso & cocoa powder", 45, "ml")],
        ["Whisk egg yolks and sugar until pale ribbons form, then fold in smooth mascarpone and softly whipped cream.", "Dip ladyfingers very briefly (1 second each) into cooled espresso and line a dish.", "Spread half the mascarpone cream, repeat a second dipped layer, and smooth the top.", "Chill at least 6 hours and dust generously with unsweetened cocoa powder right before serving."],
        "A brisk 1-second espresso dip prevents soggy biscuits while delivering bold coffee aroma.",
        "Vegetarian Italian dessert containing dairy, egg, gluten, and caffeine."
    ),
    "tuna_tartare": (
        "Tuna Tartare", "Contemporary / Japanese-French", "Appetizer / Seafood", "1 tower (~160 g)", 160, 15, 0, "Easy", 14.50,
        (260, 9, 27, 13, 2, 540, 3), (False, False, True, False, True, True, False),
        ["Fish (Raw Tuna)", "Soy", "Sesame"],
        "Hand-diced ruby sashimi-grade ahi tuna tossed in soy-lime sesame dressing, layered over creamy diced avocado and garnished with microgreens and crispy wontons.",
        [("Sashimi-grade ahi tuna, finely diced", 115, "g"), ("Ripe Hass avocado, diced", 45, "g"), ("Soy sauce, toasted sesame oil, lime & grated ginger", 18, "ml"), ("Scallions & toasted sesame seeds", 8, "g")],
        ["Keep ahi tuna icy cold and hand-dice into neat 6 mm cubes.", "Toss gently with soy sauce, toasted sesame oil, fresh lime juice, ginger, and scallions.", "Layer diced lime-seasoned avocado in a chilled ring mold, pack tuna gently on top, and lift mold cleanly.", "Garnish with sesame seeds and serve immediately."],
        "Dress the tuna right before plating so the lime acid keeps its bright ruby color.",
        "High-protein, low-carb, dairy-free raw seafood appetizer; use tamari for gluten-free."
    ),
    "waffles": (
        "Waffles", "Belgian / American", "Breakfast", "1 large Belgian waffle (~180 g)", 180, 10, 8, "Easy", 6.75,
        (470, 60, 10, 21, 20, 560, 2), (True, False, True, False, False, False, False),
        ["Gluten (Flour)", "Dairy (Milk / Butter)", "Egg"],
        "Crisp deep-pocketed golden Belgian waffle with a light airy center, served warm with butter, pure maple syrup, and fresh berries.",
        [("All-purpose flour, cornstarch & baking powder", 85, "g"), ("Milk, melted butter & separated egg", 95, "g"), ("Pure maple syrup & fresh berries", 40, "g")],
        ["Whisk flour, a spoonful of cornstarch, sugar, baking powder, and salt; beat in milk, yolk, and melted butter.", "Whip egg white to soft peaks and fold gently into the batter for extra crispness.", "Bake in a preheated brushed waffle iron 4–5 minutes until deeply golden and steam slows.", "Serve immediately with butter, maple syrup, and berries."],
        "A little cornstarch and folded whipped egg whites produce crisp pockets that stay crunchy under syrup.",
        "Vegetarian sweet breakfast containing gluten, dairy, and egg."
    ),
}


def build_database() -> Dict:
    classes_out: Dict[str, Dict] = {}
    for label in sorted(DISH_SPECS.keys()):
        (
            name, cuisine, category, serving_label, grams, prep, cook, diff, price_usd,
            (kcal, carb, pro, fat, sugar, sodium, fiber),
            (veg, vegan, halal, gf, df, low_carb, low_sod),
            allergens, short_desc, ingredients, steps, tip, diet_note,
        ) = DISH_SPECS[label]
        classes_out[label] = {
            "label": label,
            "name": name,
            "cuisine": cuisine,
            "category": category,
            "short_desc": short_desc,
            "default_serving_label": serving_label,
            "serving_grams": grams,
            "prep_time_min": prep,
            "cook_time_min": cook,
            "difficulty": diff,
            "cafeteria_price_usd": price_usd,
            "nutrition_per_serving": {
                "calories_kcal": kcal,
                "carbs_g": carb,
                "protein_g": pro,
                "fat_g": fat,
                "sugar_g": sugar,
                "sodium_mg": sodium,
                "fiber_g": fiber,
            },
            "dietary": {
                "vegetarian": veg,
                "vegan": vegan,
                "halal_friendly": halal,
                "gluten_free": gf,
                "dairy_free": df,
                "low_carb": low_carb,
                "low_sodium": low_sod,
                "allergens": allergens,
                "diet_notes": diet_note,
            },
            "ingredients": [
                {"name": iname, "amount": amt, "unit": unit} for (iname, amt, unit) in ingredients
            ],
            "steps": steps,
            "tips": tip,
        }

    assert len(classes_out) == 101, f"Expected 101 dishes, got {len(classes_out)}"
    payload = {
        "metadata": {
            "dataset_source": "Food-101 (ETH Zurich Computer Vision Laboratory, Bossard et al., ECCV 2014)",
            "official_url": "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/",
            "num_classes": len(classes_out),
            "nutrition_disclaimer": "Nutrition figures are reference estimates per standard serving (USDA FoodData Central / culinary averages). A single photo cannot determine exact portion weight, hidden oils, sugar, or sodium.",
            "dietary_disclaimer": "Ingredient and allergen tags reflect common standard recipes for reference only — always verify directly with the kitchen or restaurant for severe allergies or strict dietary/religious requirements.",
        },
        "classes": classes_out,
    }
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DB_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Fodre DB] Generated {len(classes_out)} complete Food-101 dishes at {DB_PATH}")
    return payload


if __name__ == "__main__":
    build_database()
