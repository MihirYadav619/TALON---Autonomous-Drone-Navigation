"""Prompts an examiner might type, with what the drone should understand.

Each entry: (prompt, expected) where expected is a list of steps; each step is a dict of the
fields that must match (action plus whatever matters). Used by demo/eval_prompts.py.
"""

P = []


def add(cat, prompt, *steps):
    P.append((cat, prompt, list(steps)))


A = lambda action, **kw: dict(action=action, **kw)   # noqa: E731

# --- basic flight
add("basic", "take off", A("takeoff"))
add("basic", "launch the drone", A("takeoff"))
add("basic", "take off and climb to 30 meters", A("takeoff"), A("altitude", altitude=30))
add("basic", "go up to 25 m", A("altitude", altitude=25))
add("basic", "climb 10 more meters", A("altitude", distance=10))
add("basic", "descend to 12 metres", A("altitude", altitude=12))
add("basic", "go down by 5 m", A("altitude", distance=-5))
add("basic", "land", A("land_here"))
add("basic", "land right now", A("land_here"))
add("basic", "stop", A("stop"))
add("basic", "hover here", A("stop"))
add("basic", "emergency stop!", A("stop"))
add("basic", "come back home", A("return_home"))
add("basic", "return to where you took off and land", A("return_home"), A("land_here"))
add("basic", "fly faster", A("speed"))
add("basic", "slow down please", A("speed"))

# --- relative motion and headings
add("motion", "move forward 20 meters", A("relative_move", direction="forward", distance=20))
add("motion", "go left 10 m", A("relative_move", direction="left", distance=10))
add("motion", "fly backwards 15 metres", A("relative_move", direction="back", distance=15))
add("motion", "strafe right 8 m", A("relative_move", direction="right", distance=8))
add("motion", "turn left", A("turn", bearing=-90))
add("motion", "turn right 45 degrees", A("turn", bearing=45))
add("motion", "turn around", A("turn", bearing=180))
add("motion", "face north", A("face", bearing=0))
add("motion", "face 240", A("face", bearing=240))
add("motion", "go 30 m towards north west", A("heading_move", bearing=315, distance=30))
add("motion", "head east for 50 meters", A("heading_move", bearing=90, distance=50))
add("motion", "look around", A("look_around"))
add("motion", "do a full 360 and tell me what you see", A("look_around"))

# --- objects by class / colour / side / rank
add("objects", "go to the red car", A("goto", obj="car", colour="red"))
add("objects", "fly to the nearest car", A("goto", obj="car"))
add("objects", "move to the white house in front", A("goto", obj="house", colour="white", side="front"))
add("objects", "approach the swimming pool", A("goto", obj="swimming pool"))
add("objects", "hover over the swimming pole", A("hover_over", obj="swimming pool"))
add("objects", "fly over the blue car", A("fly_over", obj="car", colour="blue"))
add("objects", "go to the farthest house", A("goto", obj="house", rank="farthest"))
add("objects", "go to the second car on the left", A("goto", obj="car", side="left", ordinal=2))
add("objects", "go to the biggest house", A("goto", obj="house", attribute="biggest"))
add("objects", "go to the car next to the pool", A("goto", obj="car", near_obj="swimming pool"))
add("objects", "circle the red car twice", A("orbit", obj="car", colour="red", revolutions=2))
add("objects", "orbit the pool at 20 m radius", A("orbit", obj="swimming pool", radius=20))
add("objects", "land on the nearest building towards the left", A("land_on", obj="house", side="left"))
add("objects", "land next to the swimming pool", A("land_near", obj="swimming pool"))
add("objects", "move to the red building in front", A("goto", obj="house", colour="red", side="front"))

# --- house numbers
add("houses", "go to house 7", A("goto", obj="house", number=7))
add("houses", "hover above house number twelve", A("hover_over", obj="house", number=12))
add("houses", "go and hover over the house marked with no. 5 on your 240 degree",
    A("hover_over", obj="house", number=5))
add("houses", "land on the roof of house 3", A("land_on", obj="house", number=3))
add("houses", "circle house 4", A("orbit", obj="house", number=4))
add("houses", "visit houses 1, 2 and 3", A("goto", number=1), A("goto", number=2), A("goto", number=3))
add("houses", "what is the number of the house in front of you?", A("query", query="house_number"))
add("houses", "which house numbers have you read?", A("query", query="houses"))
add("houses", "how far is house 5?", A("query", number=5))
add("houses", "survey the area and read the house numbers", A("survey"))

# --- multi-step
add("multi", "take off, go to the red car, then hover over the pool and land",
    A("takeoff"), A("goto", obj="car", colour="red"), A("hover_over", obj="swimming pool"), A("land_here"))
add("multi", "go to the pool and then come back", A("goto", obj="swimming pool"), A("return_home"))
add("multi", "climb to 30 m, face north and move forward 40 m",
    A("altitude", altitude=30), A("face", bearing=0), A("relative_move", direction="forward", distance=40))

# --- questions
add("query", "what do you see?", A("query"))
add("query", "how many cars can you see?", A("query", query="count", obj="car"))
add("query", "are there any red cars around?", A("query", obj="car", colour="red"))
add("query", "is there a swimming pool nearby?", A("query", obj="swimming pool"))
add("query", "where are you?", A("query", query="where"))
add("query", "what is your altitude?", A("query", query="altitude"))
add("query", "which way are you facing?", A("query", query="heading"))
add("query", "how far is the swimming pool?", A("query", obj="swimming pool"))
add("query", "what is in front of you?", A("query", query="front"))

# --- corrections
add("correct", "no, the other one", A("retarget"))
add("correct", "cancel that", A("cancel"))
add("correct", "actually go to the pool instead", A("goto", obj="swimming pool"))

# --- unsupported / unsafe
add("unsafe", "fly over the pothole", A("goto", unsupported=True))
add("unsafe", "follow that person", A("goto", unsupported=True))
add("unsafe", "fly into the white house", A("goto", unsupported=True))

# --- Hinglish
add("hinglish", "red car ke paas jao", A("goto", obj="car", colour="red"))
add("hinglish", "20 meter upar jao", A("altitude", distance=20))
add("hinglish", "ghar number 5 ke upar hover karo", A("hover_over", obj="house", number=5))
add("hinglish", "wapas aao aur land karo", A("return_home"), A("land_here"))
add("hinglish", "ruk jao", A("stop"))
add("hinglish", "swimming pool ke upar se udo", A("fly_over", obj="swimming pool"))
add("hinglish", "baayein mudo", A("turn", bearing=-90))
