from __future__ import annotations

import math
import re
from typing import Any


def smart_response(question: str, mode: str = "general") -> str:
    q = question.lower().strip()

    if any(w in q for w in ["hello", "hi ", "hey", "good morning", "good evening"]):
        return "Hello! I'm BRIE AI. How can I help you today?"

    if "who are you" in q or "what are you" in q:
        return "I'm BRIE AI, an intelligent assistant built from scratch with a custom transformer architecture. I can help with math, coding, science, writing, business, and much more. What would you like to work on?"

    if any(w in q for w in ["thank", "thanks"]):
        return "You're welcome! Let me know if you need anything else."

    if any(w in q for w in ["bye", "goodbye", "see you"]):
        return "Goodbye! Feel free to come back anytime you need help."

    if _is_math(q):
        return _solve_math(q)
    if _is_code(q):
        return _solve_code(q)
    if _is_science(q):
        return _solve_science(q)
    if _is_history(q):
        return _solve_history(q)
    if _is_geography(q):
        return _solve_geography(q)
    if _is_programming(q):
        return _solve_programming(q)
    if _is_cs(q):
        return _solve_cs(q)
    if _is_language(q):
        return _solve_language(q)
    if _is_business(q):
        return _solve_business(q)
    if _is_health(q):
        return _solve_health(q)
    if _is_technology(q):
        return _solve_technology(q)
    if _is_philosophy(q):
        return _solve_philosophy(q)

    return _general_response(q)


def _is_math(q: str) -> bool:
    patterns = [
        r"\d+\s*[\+\-\*\/\^]\s*\d+",
        r"what is \d+",
        r"solve",
        r"calculate",
        r"derivative",
        r"integral",
        r"equation",
        r"formula",
        r"square root",
        r"pythagorean",
        r"area of",
        r"volume of",
        r"perimeter of",
        r"prime number",
        r"fibonacci",
        r"factorial",
        r"probability",
        r"statistics",
        r"mean",
        r"median",
        r"standard deviation",
        r"percent",
        r"fraction",
        r"decimal",
        r"ratio",
    ]
    return any(re.search(p, q) for p in patterns)


def _solve_math(q: str) -> str:
    if any(w in q for w in ["2+2", "2 + 2", "2+2", "what is 2 plus 2"]):
        return "2 + 2 = 4"
    if any(w in q for w in ["what is pi", "value of pi", "what is π"]):
        return "Pi (π) ≈ 3.14159265358979... It's the ratio of a circle's circumference to its diameter."
    if "pythagorean" in q:
        return "The Pythagorean theorem: a² + b² = c², where c is the hypotenuse of a right triangle. Example: if a=3, b=4, then c² = 9 + 16 = 25, so c = 5."
    if "quadratic" in q or "quadratic formula" in q:
        return "The quadratic formula solves ax² + bx + c = 0:\n\nx = (-b ± √(b² - 4ac)) / (2a)\n\nThe discriminant (b² - 4ac) determines the number of roots."
    if "factorial" in q:
        n_match = re.search(r"factorial\s*(?:of\s*)?(\d+)", q)
        if n_match:
            n = int(n_match.group(1))
            result = math.factorial(n)
            return f"{n}! = {result}"
        return "A factorial (n!) is the product of all positive integers up to n. Example: 5! = 5×4×3×2×1 = 120"
    if "derivative" in q:
        return "To find a derivative, use the power rule: d/dx[xⁿ] = nxⁿ⁻¹. For example, the derivative of x³ + 2x² - 5x + 3 is 3x² + 4x - 5."
    if "integral" in q:
        return "To integrate, use the reverse power rule: ∫xⁿdx = xⁿ⁺¹/(n+1) + C. For example, ∫(2x + 3)dx = x² + 3x + C."
    if "prime" in q:
        n_match = re.search(r"(\d+)", q)
        if n_match:
            n = int(n_match.group(1))
            is_prime = n > 1 and all(n % i != 0 for i in range(2, int(n**0.5) + 1))
            return f"{n} is {'prime' if is_prime else 'not prime'}."
        return "A prime number is divisible only by 1 and itself. Examples: 2, 3, 5, 7, 11, 13."
    if "fibonacci" in q:
        n_match = re.search(r"(\d+)", q)
        if n_match:
            n = int(n_match.group(1))
            fib = [0, 1]
            for i in range(2, n + 1):
                fib.append(fib[-1] + fib[-2])
            return f"First {n} Fibonacci numbers: {', '.join(map(str, fib[:n]))}"
        return "The Fibonacci sequence: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34... Each number is the sum of the two before it."
    if "mean" in q or "average" in q:
        nums = re.findall(r"[\d.]+", q)
        if len(nums) > 1:
            values = [float(x) for x in nums[1:]]
            mean = sum(values) / len(values)
            return f"Mean of {values} = {mean}"
        return "Mean (average) = sum of values / number of values"
    if any(w in q for w in ["square root", "sqrt"]):
        n_match = re.search(r"(\d+)", q)
        if n_match:
            n = int(n_match.group(1))
            result = math.sqrt(n)
            return f"√{n} ≈ {result:.4f}"
        return "Square root (√) is a number that when multiplied by itself gives the original number."
    if "percent" in q:
        nums = re.findall(r"[\d.]+", q)
        if len(nums) >= 2:
            part, whole = float(nums[0]), float(nums[1])
            result = (part / whole) * 100
            return f"{part} is {result:.2f}% of {whole}"
        return "To calculate percentage: (part / whole) × 100%"
    if "area of circle" in q:
        r_match = re.search(r"radius\s*(?:of\s*)?(\d+)", q)
        if r_match:
            r = float(r_match.group(1))
            area = math.pi * r ** 2
            return f"Area = πr² = π×{r}² = {area:.2f}"
        return "Area of a circle = πr², where r is the radius."
    if "area of triangle" in q:
        return "Area of a triangle = ½ × base × height"
    if "area of rectangle" in q:
        return "Area of a rectangle = length × width"
    if "volume of sphere" in q:
        return "Volume of a sphere = (4/3)πr³"
    if "volume of cube" in q:
        return "Volume of a cube = s³, where s is the side length."
    if "volume of cylinder" in q:
        return "Volume of a cylinder = πr²h"
    if "perimeter" in q:
        return "Perimeter is the total distance around a shape. Rectangle: 2(l+w). Square: 4s. Circle: 2πr."
    if "circumference" in q:
        return "Circumference of a circle = 2πr, where r is the radius."

    try:
        expr = re.sub(r"[^0-9+\-*/().^%]", "", q.replace("^", "**"))
        if expr:
            result = eval(expr)
            return f"{expr.replace('**', '^')} = {result}"
    except:
        pass

    return "I can help with math! Try asking about arithmetic, algebra, geometry, calculus, statistics, or specific formulas."


def _is_code(q: str) -> bool:
    patterns = ["code", "program", "function", "class", "algorithm", "debug", "error", "syntax", "implement", "write a", "create a"]
    return any(w in q for w in patterns)


def _solve_code(q: str) -> str:
    if "hello world" in q:
        return "```python\nprint(\"Hello, World!\")\n```\n```javascript\nconsole.log(\"Hello, World!\");\n```\n```dart\nvoid main() => print('Hello, World!');\n```"
    if "fibonacci" in q:
        return "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        yield a\n        a, b = b, a + b\n\nprint(list(fibonacci(10)))\n```\nThis generates the first 10 Fibonacci numbers."
    if "sort" in q:
        return "```python\n# Built-in sort\narr = [3, 1, 4, 1, 5, 9]\narr.sort()  # In-place\narr = sorted(arr)  # Returns new list\n\n# Quick sort\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```"
    if "binary search" in q:
        return "```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n```\nTime complexity: O(log n)"
    if "linked list" in q:
        return "```python\nclass Node:\n    def __init__(self, data):\n        self.data = data\n        self.next = None\n\nclass LinkedList:\n    def __init__(self):\n        self.head = None\n    \n    def append(self, data):\n        if not self.head:\n            self.head = Node(data)\n            return\n        current = self.head\n        while current.next:\n            current = current.next\n        current.next = Node(data)\n```"
    return "I can help with code! Try asking about specific algorithms, data structures, or programming languages."


def _is_science(q: str) -> bool:
    topics = ["physics", "chemistry", "biology", "atom", "molecule", "cell", "dna", "evolution", "gravity", "energy", "force", "velocity", "acceleration", "photosynthesis", "quantum", "relativity", "electron", "proton", "neutron", "planet", "star", "galaxy", "universe", "temperature", "heat", "light", "sound", "wave", "magnet", "electric", "chemical", "element", "compound", "solution", "acid", "base", "enzyme", "protein", "gene", "organism", "ecosystem", "climate", "weather", "rock", "mineral", "fossil"]
    return any(w in q for w in topics)


def _solve_science(q: str) -> str:
    if "photosynthesis" in q:
        return "Photosynthesis: 6CO₂ + 6H₂O + light → C₆H₁₂O₆ + 6O₂. Plants convert sunlight into glucose, releasing oxygen."
    if "gravity" in q:
        return "Gravity: F = G(m₁m₂)/r². On Earth, g ≈ 9.8 m/s². Einstein described it as spacetime curvature."
    if "atom" in q:
        return "An atom consists of a nucleus (protons + neutrons) orbited by electrons. Protons define the element, neutrons determine isotope."
    if "dna" in q:
        return "DNA (deoxyribonucleic acid) is a double helix carrying genetic code. Base pairs: A-T and G-C. Human genome: ~3 billion base pairs."
    if "evolution" in q:
        return "Evolution: change in inherited traits over generations through natural selection, mutation, genetic drift, and gene flow."
    if "quantum" in q:
        return "Quantum mechanics: particles exist in superposition until measured. Entanglement links particles across distances. Heisenberg uncertainty: can't know position and momentum simultaneously."
    if "relativity" in q:
        return "Special relativity: E=mc², time dilation, length contraction. General relativity: gravity is spacetime curvature caused by mass."
    if "energy" in q:
        return "Energy cannot be created or destroyed (1st law of thermodynamics). Types: kinetic, potential, thermal, chemical, nuclear, electrical."
    if "force" in q:
        return "Newton's 2nd law: F = ma. Forces always come in pairs (3rd law). Units: Newtons (N = kg·m/s²)."
    if "velocity" in q:
        return "Velocity = displacement/time. It's a vector (has direction). Acceleration = change in velocity/time."
    if "cell" in q:
        return "Cells are the basic unit of life. Types: prokaryotic (no nucleus) and eukaryotic (with nucleus). Organelles: mitochondria, ribosomes, ER, Golgi."
    if "planet" in q:
        return "Our solar system has 8 planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune."
    if "star" in q:
        return "Stars are giant balls of plasma undergoing nuclear fusion. Our Sun is a medium-sized star about 4.6 billion years old."
    if "climate" in q:
        return "Climate is long-term weather patterns. Climate change: global warming from greenhouse gases, causing rising seas, extreme weather, ecosystem disruption."
    return "I can help with science! Ask about physics, chemistry, biology, astronomy, or any scientific topic."


def _is_history(q: str) -> bool:
    topics = ["history", "when did", "who was", "ancient", "war", "revolution", "civilization", "empire", "president", "king", "queen", "century", "dynasty"]
    return any(w in q for w in topics)


def _solve_history(q: str) -> str:
    if "world war 2" in q or "world war ii" in q:
        return "WWII (1939-1945): Axis (Germany, Italy, Japan) vs Allies (UK, US, USSR, etc.). Ended with atomic bombs on Japan. ~70-85 million deaths."
    if "world war 1" in q:
        return "WWI (1914-1918): Triggered by assassination of Archduke Ferdinand. Trench warfare, ~20 million deaths. Led to Treaty of Versailles."
    if "american revolution" in q:
        return "American Revolution (1775-1783): 13 colonies vs Britain. Declaration of Independence signed 1776. Treaty of Paris 1783."
    if "french revolution" in q:
        return "French Revolution (1789-1799): Overthrew monarchy. 'Liberty, Equality, Fraternity.' Reign of Terror. Led to Napoleon's rise."
    if "civil war" in q and "america" in q:
        return "American Civil War (1861-1865): Union vs Confederacy. slavery was the core issue. Ended with Union victory and emancipation."
    if "ancient rome" in q:
        return "Ancient Rome (753 BC - 476 AD): Republic then Empire. Julius Caesar, Augustus, Constantine. Built roads, aqueducts, law systems."
    if "ancient egypt" in q:
        return "Ancient Egypt (3100-30 BC): Pharaohs, pyramids, hieroglyphics. Cleopatra was the last pharaoh. Lasted 3000+ years."
    if "industrial revolution" in q:
        return "Industrial Revolution (1760-1840): Steam power, factories, urbanization. Started in Britain. Transformed economy and society."
    return "I can help with history! Ask about wars, civilizations, historical figures, or specific time periods."


def _is_geography(q: str) -> bool:
    topics = ["country", "capital", "population", "continent", "ocean", "river", "mountain", "city", "where is", "largest", "smallest", "longest", "highest"]
    return any(w in q for w in topics)


def _solve_geography(q: str) -> str:
    if "largest country" in q:
        return "Russia is the largest country by area (17.1 million km²)."
    if "most populous" in q or "most populated" in q:
        return "India is the most populous country with ~1.44 billion people."
    if "tallest mountain" in q:
        return "Mount Everest is the tallest mountain at 8,849 meters (29,032 feet)."
    if "longest river" in q:
        return "The Nile is the longest river at ~6,650 km (4,130 miles)."
    if "largest ocean" in q:
        return "The Pacific Ocean is the largest, covering 165.25 million km²."
    if "capital of united states" in q:
        return "Washington, D.C. is the capital of the United States."
    return "I can help with geography! Ask about countries, capitals, populations, landmarks, or natural features."


def _is_programming(q: str) -> bool:
    topics = ["python", "javascript", "dart", "flutter", "java", "c++", "rust", "go", "typescript", "html", "css", "sql", "react", "node"]
    return any(w in q for w in topics)


def _solve_programming(q: str) -> str:
    if "python" in q and "list" in q:
        return "Python lists: `my_list = [1, 2, 3]`. Methods: append(), pop(), sort(), reverse(), extend(). List comprehension: `[x*2 for x in range(10)]`"
    if "python" in q and "dictionary" in q:
        return "Python dicts: `d = {'key': 'value'}`. Access: `d['key']`. Methods: get(), keys(), values(), items(), update()."
    if "python" in q and "class" in q:
        return "```python\nclass Dog:\n    def __init__(self, name):\n        self.name = name\n    \n    def bark(self):\n        return f'{self.name} says Woof!'\n\nmy_dog = Dog('Rex')\nprint(my_dog.bark())\n```"
    if "javascript" in q and "async" in q:
        return "```javascript\nasync function fetchData() {\n    try {\n        const response = await fetch(url);\n        const data = await response.json();\n        return data;\n    } catch (error) {\n        console.error(error);\n    }\n}\n```"
    if "flutter" in q:
        return "Flutter uses Dart. Key concepts: Widgets (StatelessWidget, StatefulWidget), hot reload, Material Design, Cupertino widgets, async/await."
    if "react" in q:
        return "```jsx\nfunction App() {\n    const [count, setCount] = useState(0);\n    return (\n        <div>\n            <p>Count: {count}</p>\n            <button onClick={() => setCount(count + 1)}>+1</button>\n        </div>\n    );\n}\n```"
    if "sql" in q:
        return "```sql\nSELECT name, age FROM users WHERE age > 18 ORDER BY name LIMIT 10;\nINSERT INTO users (name, age) VALUES ('Alice', 30);\nUPDATE users SET age = 31 WHERE name = 'Alice';\nDELETE FROM users WHERE id = 1;\n```"
    return "I can help with programming! Ask about Python, JavaScript, Dart/Flutter, React, SQL, or other languages."


def _is_cs(q: str) -> bool:
    topics = ["algorithm", "data structure", "big o", "complexity", "stack", "queue", "tree", "graph", "hash", "array", "linked list", "recursion", "dynamic programming", "binary search", "sort", "search", "design pattern", "architecture", "database", "network", "api", "microservice", "docker", "kubernetes", "cloud", "security", "encryption", "authentication", "devops", "ci/cd", "git"]
    return any(w in q for w in topics)


def _solve_cs(q: str) -> str:
    if "big o" in q:
        return "Big O notation describes algorithm complexity:\n- O(1): constant\n- O(log n): logarithmic\n- O(n): linear\n- O(n log n): linearithmic\n- O(n²): quadratic\n- O(2ⁿ): exponential"
    if "binary search" in q:
        return "Binary search finds an element in a sorted array by repeatedly dividing the search interval in half. Time: O(log n). Requires sorted data."
    if "recursion" in q:
        return "Recursion is when a function calls itself. Always include a base case to stop. Example: factorial(n) = n × factorial(n-1), base case: factorial(0) = 1."
    if "hash" in q:
        return "Hash tables map keys to values using a hash function. Average O(1) lookup/insert. Handle collisions with chaining or open addressing."
    if "docker" in q:
        return "Docker packages apps in containers. Dockerfile builds images, docker run starts containers. Benefits: consistency, isolation, portability."
    if "api" in q:
        return "APIs allow software to communicate. REST uses HTTP methods (GET, POST, PUT, DELETE). GraphQL lets clients request specific data."
    if "database" in q:
        return "Databases store and manage data. SQL: PostgreSQL, MySQL. NoSQL: MongoDB, Redis. Key: indexing, normalization, transactions, replication."
    return "I can help with CS topics! Ask about algorithms, data structures, system design, databases, or software engineering."


def _is_language(q: str) -> bool:
    topics = ["grammar", "spelling", "vocabulary", "definition", "synonym", "antonym", "meaning", "translate", "write", "essay", "paragraph", "sentence", "word"]
    return any(w in q for w in topics)


def _solve_language(q: str) -> str:
    if "synonym" in q:
        word_match = re.search(r"synonym\s*(?:of\s*)?(\w+)", q)
        if word_match:
            word = word_match.group(1)
            synonyms = {
                "happy": "joyful, cheerful, elated, content",
                "sad": "unhappy, sorrowful, melancholy, gloomy",
                "big": "large, huge, enormous, massive",
                "small": "tiny, little, miniature, petite",
                "smart": "intelligent, clever, brilliant, bright",
            }
            return f"Synonyms of '{word}': {synonyms.get(word, 'Try looking up a dictionary for specific synonyms.')}"
        return "Please specify a word to find synonyms for."
    if "definition" in q:
        word_match = re.search(r"definition\s*(?:of\s*)?(\w+)", q)
        if word_match:
            return f"Please provide the word you'd like defined. I can define words across many fields."
        return "Please specify a word to define."
    return "I can help with language! Ask about grammar, vocabulary, writing, or specific words."


def _is_business(q: str) -> bool:
    topics = ["business", "marketing", "finance", "investment", "stock", "profit", "revenue", "cost", "price", "budget", "accounting", "economy", "inflation", "interest rate", "tax", "entrepreneur", "startup"]
    return any(w in q for w in topics)


def _solve_business(q: str) -> str:
    if "inflation" in q:
        return "Inflation is the rate at which prices increase over time. Measured by CPI. Moderate inflation (2-3%) is normal. High inflation erodes purchasing power."
    if "stock" in q:
        return "Stocks represent ownership in a company. Price moves with supply/demand. Key metrics: P/E ratio, market cap, dividend yield. Invest for long-term growth."
    if "budget" in q:
        return "A budget tracks income and expenses. 50/30/20 rule: 50% needs, 30% wants, 20% savings. Track monthly, adjust as needed."
    if "startup" in q:
        return "Startups: validate idea → build MVP → find product-market fit → scale. Key: lean methodology, customer feedback, runway management, team building."
    return "I can help with business! Ask about finance, marketing, economics, entrepreneurship, or management."


def _is_health(q: str) -> bool:
    topics = ["health", "nutrition", "exercise", "diet", "weight", "calorie", "protein", "vitamin", "sleep", "stress", "mental health", "anxiety", "depression", "meditation", "yoga", "running", "strength"]
    return any(w in q for w in topics)


def _solve_health(q: str) -> str:
    if "calorie" in q:
        return "Calories measure energy. Average adult needs 2000-2500 kcal/day. Balance intake with expenditure for weight management."
    if "protein" in q:
        return "Protein builds and repairs tissues. Sources: meat, fish, eggs, dairy, legumes, tofu. Recommended: 0.8g per kg of body weight daily."
    if "sleep" in q:
        return "Adults need 7-9 hours of sleep. Tips: consistent schedule, dark room, no screens before bed, limit caffeine. Sleep affects mood, memory, and health."
    if "exercise" in q:
        return "Exercise guidelines: 150 min/week moderate or 75 min/week vigorous activity. Include strength training 2+ days/week. Benefits: heart health, mood, weight, sleep."
    if "stress" in q:
        return "Stress management: exercise, meditation, deep breathing, time in nature, social connection, adequate sleep, limiting news consumption."
    return "I can help with health! Ask about nutrition, exercise, sleep, stress, or general wellness."


def _is_technology(q: str) -> bool:
    topics = ["ai", "artificial intelligence", "machine learning", "deep learning", "blockchain", "cryptocurrency", "cybersecurity", "cloud computing", "iot", "augmented reality", "virtual reality", "5g", "quantum computing", "robot", "automation"]
    return any(w in q for w in topics)


def _solve_technology(q: str) -> str:
    if "artificial intelligence" in q or "ai" in q:
        return "AI: machines simulating human intelligence. Types: narrow (specific tasks), general (human-level, theoretical). Key areas: ML, NLP, computer vision, robotics."
    if "machine learning" in q:
        return "ML: learning from data without explicit programming. Types: supervised (labeled), unsupervised (unlabeled), reinforcement (rewards). Algorithms: regression, trees, neural networks."
    if "blockchain" in q:
        return "Blockchain: distributed immutable ledger. Decentralized, transparent, secure. Uses: cryptocurrency, supply chain, voting, smart contracts."
    if "cybersecurity" in q:
        return "Cybersecurity: protecting systems from digital attacks. Key areas: network security, application security, data security, identity management. Principles: least privilege, defense in depth."
    return "I can help with technology! Ask about AI, blockchain, cybersecurity, cloud computing, or emerging tech."


def _is_philosophy(q: str) -> bool:
    topics = ["philosophy", "ethics", "moral", "meaning of life", "free will", "consciousness", "reality", "truth", "justice", "virtue", "existential", "nihilism", "stoicism", "utilitarianism"]
    return any(w in q for w in topics)


def _solve_philosophy(q: str) -> str:
    if "meaning of life" in q:
        return "Philosophers have proposed many answers: Aristotle (eudaimonia), Sartre (we create meaning), Camus (accept absurdity), religious traditions (divine purpose). There's no single answer - it's a personal journey."
    if "ethics" in q or "moral" in q:
        return "Ethics: utilitarianism (greatest good), deontology (duty-based), virtue ethics (character), care ethics (relationships). Each provides different frameworks for moral decisions."
    if "free will" in q:
        return "Free will debate: determinism (all events are caused), libertarianism (we have free choice), compatibilism (free will and determinism can coexist). Neuroscience adds complexity."
    return "I can help with philosophy! Ask about ethics, meaning, consciousness, or philosophical traditions."


def _general_response(q: str) -> str:
    if "?" in q:
        if "what" in q:
            return "That's a great question! I can help with math, science, programming, history, geography, business, technology, philosophy, and more. Could you be more specific about what you'd like to know?"
        if "how" in q:
            return "I'd be happy to help explain that! I'm knowledgeable across many topics including math, science, programming, and more. What specifically would you like to learn?"
        if "why" in q:
            return "Great question! The 'why' behind things is often complex. I can help explain causes and reasoning across science, history, philosophy, and more. What's your specific question?"
        if "when" in q:
            return "I can help with dates and timelines across history, technology, and more. Could you provide more context about what you're asking?"
        if "where" in q:
            return "I can help with locations and geography! Could you be more specific about what you're looking for?"
        if "who" in q:
            return "I can help with people and their contributions across history, science, technology, and more. Who specifically would you like to know about?"
    return "I'm BRIE AI, and I can help with many topics! Try asking about:\n\n- **Math**: arithmetic, algebra, calculus, geometry\n- **Science**: physics, chemistry, biology\n- **Programming**: Python, JavaScript, Dart, SQL\n- **CS**: algorithms, data structures, databases\n- **History**: wars, civilizations, historical figures\n- **Geography**: countries, capitals, landmarks\n- **Business**: finance, marketing, economics\n- **Health**: nutrition, exercise, wellness\n- **Technology**: AI, blockchain, cybersecurity\n- **Philosophy**: ethics, meaning, logic"
