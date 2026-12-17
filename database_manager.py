import sqlite3
import json
import os

# Default disease information for all 38 PlantVillage classes
# Used to auto-populate the database if it's empty.
DEFAULT_DISEASE_INFO = {
    "Apple___Apple_scab": {
        "name": "Apple Scab",
        "description": "Fungal disease causing dark, scabby lesions on apple leaves and fruit.",
        "symptoms": [
            "Olive-brown spots on leaves",
            "Rough, scabby patches on fruit",
            "Premature leaf drop"
        ],
        "treatment": [
            "Apply fungicides during early season",
            "Remove infected leaves and fruit",
            "Prune trees to improve airflow"
        ],
        "prevention": [
            "Plant resistant varieties",
            "Avoid overhead irrigation",
            "Clean up fallen leaves and fruit each season"
        ]
    },
    "Apple___Black_rot": {
        "name": "Apple Black Rot",
        "description": "Fungal disease affecting fruit, leaves, and branches of apple trees.",
        "symptoms": [
            "Purple leaf spots with tan centers",
            "Sunken brown spots on fruit with concentric rings",
            "Cankers on branches"
        ],
        "treatment": [
            "Prune and destroy infected twigs and cankers",
            "Use protective fungicide sprays",
            "Remove mummified fruit"
        ],
        "prevention": [
            "Maintain good tree sanitation",
            "Avoid wounding trees",
            "Plant resistant cultivars when possible"
        ]
    },
    "Apple___Cedar_apple_rust": {
        "name": "Cedar Apple Rust",
        "description": "Rust disease requiring both apple and juniper hosts to complete its life cycle.",
        "symptoms": [
            "Yellow-orange leaf spots",
            "Lesions with small black dots",
            "Premature leaf drop and deformed fruit"
        ],
        "treatment": [
            "Apply rust-targeting fungicides at bud break",
            "Remove nearby infected junipers where feasible"
        ],
        "prevention": [
            "Plant resistant apple varieties",
            "Separate apples from juniper or cedar hosts",
            "Maintain good air circulation"
        ]
    },
    "Apple___healthy": {
        "name": "Apple (Healthy)",
        "description": "Healthy apple foliage showing normal green color and texture.",
        "symptoms": [
            "Uniform green leaves",
            "No spots, lesions, or distortions",
            "Normal growth and canopy density"
        ],
        "treatment": [],
        "prevention": [
            "Maintain balanced fertilization",
            "Prune properly for light and airflow",
            "Monitor regularly for pests and diseases"
        ]
    },
    "Blueberry___healthy": {
        "name": "Blueberry (Healthy)",
        "description": "Healthy blueberry leaves without signs of stress or disease.",
        "symptoms": [
            "Even green foliage (or normal varietal color)",
            "No spots or necrotic areas",
            "Vigorous shoot and bud development"
        ],
        "treatment": [],
        "prevention": [
            "Maintain acidic, well-drained soil",
            "Mulch to conserve moisture",
            "Monitor for insects and fungal issues"
        ]
    },
    "Cherry___Powdery_mildew": {
        "name": "Cherry Powdery Mildew",
        "description": "Fungal disease forming white powdery growth on cherry leaves.",
        "symptoms": [
            "White, talc-like powder on upper leaf surfaces",
            "Leaf curling and distortion",
            "Reduced vigor and yield"
        ],
        "treatment": [
            "Apply sulfur or systemic fungicides",
            "Prune infected shoots",
            "Improve canopy air circulation"
        ],
        "prevention": [
            "Avoid overly dense plantings",
            "Water at soil level rather than overhead",
            "Choose tolerant varieties when possible"
        ]
    },
    "Cherry___healthy": {
        "name": "Cherry (Healthy)",
        "description": "Healthy cherry foliage with no visible disease or stress.",
        "symptoms": [
            "Glossy green leaves",
            "Normal leaf shape and size",
            "No powdery or necrotic lesions"
        ],
        "treatment": [],
        "prevention": [
            "Maintain good pruning and sanitation",
            "Irrigate properly to avoid drought stress",
            "Monitor for insects and fungal diseases"
        ]
    },
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": {
        "name": "Corn Gray Leaf Spot",
        "description": "Fungal leaf spot causing rectangular gray lesions on maize leaves.",
        "symptoms": [
            "Small tan spots that elongate between veins",
            "Rectangular, gray lesions",
            "Leaf blight in severe infections"
        ],
        "treatment": [
            "Apply foliar fungicides at early symptom onset",
            "Use crop rotation",
            "Incorporate or remove infected residue"
        ],
        "prevention": [
            "Plant resistant hybrids",
            "Rotate with non-host crops",
            "Reduce corn residue on soil surface"
        ]
    },
    "Corn___Common_rust": {
        "name": "Corn Common Rust",
        "description": "Rust disease producing reddish-brown pustules on corn leaves.",
        "symptoms": [
            "Cinnamon-brown pustules on leaf surfaces",
            "Yellowing around pustules",
            "Reduced photosynthesis and yield in heavy infections"
        ],
        "treatment": [
            "Use fungicides in high-risk situations",
            "Remove severely infected plants in small plots"
        ],
        "prevention": [
            "Plant resistant corn hybrids",
            "Avoid very late planting dates",
            "Monitor susceptible fields early"
        ]
    },
    "Corn___Northern_Leaf_Blight": {
        "name": "Corn Northern Leaf Blight",
        "description": "Fungal disease causing large, cigar-shaped lesions on corn leaves.",
        "symptoms": [
            "Long, gray-green lesions that turn tan",
            "Coalescing lesions leading to blighted leaves"
        ],
        "treatment": [
            "Apply fungicides around tasseling in high-pressure fields",
            "Manage residues with tillage or removal"
        ],
        "prevention": [
            "Plant resistant hybrids",
            "Rotate crops",
            "Reduce infected residue in the field"
        ]
    },
    "Corn___healthy": {
        "name": "Corn (Healthy)",
        "description": "Healthy maize foliage without disease lesions.",
        "symptoms": [
            "Uniform green leaves",
            "No rust pustules or blight lesions",
            "Strong stalks and normal ear development"
        ],
        "treatment": [],
        "prevention": [
            "Balanced fertilization",
            "Proper plant density and spacing",
            "Regular scouting for pests and diseases"
        ]
    },
    "Grape___Black_rot": {
        "name": "Grape Black Rot",
        "description": "Fungal disease that rots grapes and damages leaves.",
        "symptoms": [
            "Brown leaf spots with dark margins",
            "Bird’s-eye spots on berries that shrivel into mummies",
            "Cankers on shoots"
        ],
        "treatment": [
            "Apply fungicides starting early in the season",
            "Remove mummified berries and infected canes"
        ],
        "prevention": [
            "Prune and trellis vines for airflow",
            "Maintain vineyard sanitation",
            "Use resistant varieties where available"
        ]
    },
    "Grape___Esca_(Black_Measles)": {
        "name": "Grape Esca (Black Measles)",
        "description": "Complex trunk disease causing leaf striping and berry spotting.",
        "symptoms": [
            "Tiger-stripe chlorosis and necrosis on leaves",
            "Black spotting on berries",
            "Cane and trunk dieback"
        ],
        "treatment": [
            "Remove infected wood and dead arms",
            "Support vine vigor with good nutrition"
        ],
        "prevention": [
            "Avoid large pruning wounds",
            "Disinfect pruning tools",
            "Plant healthy nursery stock"
        ]
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "name": "Grape Leaf Blight (Isariopsis Leaf Spot)",
        "description": "Leaf spot disease resulting in blighted grape foliage.",
        "symptoms": [
            "Angular dark spots on leaves",
            "Yellow halos around lesions",
            "Premature defoliation in severe cases"
        ],
        "treatment": [
            "Use protective fungicides",
            "Remove heavily infected leaves",
            "Improve canopy airflow"
        ],
        "prevention": [
            "Proper vine spacing",
            "Regular pruning and sanitation",
            "Avoid overhead irrigation"
        ]
    },
    "Grape___healthy": {
        "name": "Grape (Healthy)",
        "description": "Healthy grape leaves with normal green color.",
        "symptoms": [
            "No spots, striping, or curling",
            "Regular leaf shape and texture"
        ],
        "treatment": [],
        "prevention": [
            "Balanced nutrition and irrigation",
            "Regular monitoring for early disease signs"
        ]
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "name": "Citrus Greening (HLB)",
        "description": "Serious bacterial disease spread by psyllid insects, severely affecting citrus trees.",
        "symptoms": [
            "Blotchy leaf yellowing",
            "Small, misshapen, bitter fruit",
            "Branch dieback and overall tree decline"
        ],
        "treatment": [
            "No cure; remove and destroy infected trees",
            "Control psyllid vectors with insecticides"
        ],
        "prevention": [
            "Use certified disease-free planting material",
            "Aggressive vector monitoring and control",
            "Rogue infected trees early"
        ]
    },
    "Peach___Bacterial_spot": {
        "name": "Peach Bacterial Spot",
        "description": "Bacterial disease causing lesions on leaves and fruit of peach.",
        "symptoms": [
            "Small, dark, angular leaf spots that may drop out (shot-hole)",
            "Pitted, rough lesions on fruit"
        ],
        "treatment": [
            "Apply copper or other bactericides in dormant/early season",
            "Prune to improve airflow and drying"
        ],
        "prevention": [
            "Plant tolerant cultivars",
            "Avoid overhead irrigation",
            "Reduce tree stress through proper care"
        ]
    },
    "Peach___healthy": {
        "name": "Peach (Healthy)",
        "description": "Healthy peach foliage."
        ,
        "symptoms": [
            "Even green leaves",
            "No spots, curling, or distortion"
        ],
        "treatment": [],
        "prevention": [
            "Prune correctly",
            "Maintain adequate fertilization and irrigation",
            "Scout for pests and diseases regularly"
        ]
    },
    "Pepper,_bell___Bacterial_spot": {
        "name": "Bell Pepper Bacterial Spot",
        "description": "Bacterial disease causing spots on pepper leaves and fruit.",
        "symptoms": [
            "Water-soaked leaf spots becoming brown with yellow halos",
            "Scabby lesions on fruit"
        ],
        "treatment": [
            "Copper-based sprays",
            "Remove severely affected plants in small plots"
        ],
        "prevention": [
            "Use certified seed and transplants",
            "Avoid working plants when wet",
            "Rotate away from solanaceous crops"
        ]
    },
    "Pepper,_bell___healthy": {
        "name": "Bell Pepper (Healthy)",
        "description": "Healthy bell pepper foliage.",
        "symptoms": [
            "Dark-green, glossy leaves",
            "No spotting, wilting, or distortion"
        ],
        "treatment": [],
        "prevention": [
            "Good drainage and spacing",
            "Balanced fertilization",
            "Monitor for insects and diseases"
        ]
    },
    "Potato___Early_blight": {
        "name": "Potato Early Blight",
        "description": "Fungal disease forming concentric ring lesions on potato leaves.",
        "symptoms": [
            "Brown spots with target-like concentric rings",
            "Yellowing tissue around lesions",
            "Early leaf drop"
        ],
        "treatment": [
            "Apply protectant fungicides",
            "Remove infected debris",
            "Maintain good plant nutrition"
        ],
        "prevention": [
            "Rotate out of potatoes for several years",
            "Avoid overhead watering",
            "Plant tolerant varieties where available"
        ]
    },
    "Potato___Late_blight": {
        "name": "Potato Late Blight",
        "description": "Aggressive disease causing rapid blight of potato leaves and tubers.",
        "symptoms": [
            "Water-soaked leaf lesions with white sporulation at edges",
            "Tuber rot and brown discoloration",
            "Rapid plant collapse in favorable conditions"
        ],
        "treatment": [
            "Use systemic and protectant fungicides",
            "Destroy infected plants and tubers"
        ],
        "prevention": [
            "Plant resistant varieties",
            "Avoid prolonged leaf wetness",
            "Careful storage of tubers in dry, cool conditions"
        ]
    },
    "Potato___healthy": {
        "name": "Potato (Healthy)",
        "description": "Healthy potato foliage.",
        "symptoms": [
            "Uniform green leaves",
            "No blight or spot lesions",
            "Normal canopy development"
        ],
        "treatment": [],
        "prevention": [
            "Use certified seed",
            "Rotate crops",
            "Monitor regularly for early disease symptoms"
        ]
    },
    "Raspberry___healthy": {
        "name": "Raspberry (Healthy)",
        "description": "Healthy raspberry plants with no visible disease.",
        "symptoms": [
            "Green, turgid leaves",
            "No spots or cane lesions"
        ],
        "treatment": [],
        "prevention": [
            "Maintain good air circulation",
            "Prune and thin canes as needed",
            "Control weeds and excess moisture"
        ]
    },
    "Soybean___healthy": {
        "name": "Soybean (Healthy)",
        "description": "Healthy soybean foliage.",
        "symptoms": [
            "Uniform green canopy",
            "No rust or leaf spot lesions"
        ],
        "treatment": [],
        "prevention": [
            "Balanced fertilization",
            "Disease-resistant varieties",
            "Crop rotation and scouting"
        ]
    },
    "Squash___Powdery_mildew": {
        "name": "Squash Powdery Mildew",
        "description": "Common fungal disease on cucurbits forming white patches on leaves.",
        "symptoms": [
            "White powdery growth on leaf surfaces",
            "Yellowing and premature leaf death"
        ],
        "treatment": [
            "Apply sulfur or systemic fungicides",
            "Remove severely infected leaves"
        ],
        "prevention": [
            "Choose resistant varieties",
            "Avoid overcrowding plants",
            "Ensure good airflow in the canopy"
        ]
    },
    "Strawberry___Leaf_scorch": {
        "name": "Strawberry Leaf Scorch",
        "description": "Fungal disease causing scorched-looking strawberry leaves.",
        "symptoms": [
            "Small purple spots merging into reddish-brown areas",
            "Scorched or burned leaf margins"
        ],
        "treatment": [
            "Use fungicide sprays",
            "Remove infected leaves",
            "Improve soil drainage"
        ],
        "prevention": [
            "Avoid overhead irrigation",
            "Provide adequate spacing",
            "Remove old plant debris"
        ]
    },
    "Strawberry___healthy": {
        "name": "Strawberry (Healthy)",
        "description": "Healthy strawberry foliage.",
        "symptoms": [
            "Green trifoliate leaves",
            "No scorch or spotting"
        ],
        "treatment": [],
        "prevention": [
            "Use clean planting material",
            "Mulch around plants",
            "Regularly scout for pests and diseases"
        ]
    },
    "Tomato___Bacterial_spot": {
        "name": "Tomato Bacterial Spot",
        "description": "Bacterial disease affecting leaves, stems, and fruit of tomato.",
        "symptoms": [
            "Small, dark, water-soaked leaf spots",
            "Rough, corky lesions on fruit",
            "Defoliation in severe cases"
        ],
        "treatment": [
            "Apply copper-based bactericides",
            "Remove infected plant material"
        ],
        "prevention": [
            "Use pathogen-free seed and transplants",
            "Avoid handling plants when wet",
            "Rotate crops away from tomatoes and peppers"
        ]
    },
    "Tomato___Early_blight": {
        "name": "Tomato Early Blight",
        "description": "Fungal disease producing target-spot lesions on tomato leaves.",
        "symptoms": [
            "Brown circular spots with concentric rings",
            "Yellowing and defoliation starting from lower leaves"
        ],
        "treatment": [
            "Apply fungicides regularly during humid periods",
            "Remove infected lower leaves",
            "Stake and prune plants for airflow"
        ],
        "prevention": [
            "Rotate crops",
            "Avoid overhead irrigation",
            "Mulch soil to reduce splash"
        ]
    },
    "Tomato___Late_blight": {
        "name": "Tomato Late Blight",
        "description": "Devastating disease affecting tomato foliage and fruit.",
        "symptoms": [
            "Water-soaked leaf lesions with white growth on undersides",
            "Fruit rot and brown, greasy lesions",
            "Rapid plant collapse"
        ],
        "treatment": [
            "Use systemic fungicides",
            "Remove and destroy infected plants quickly"
        ],
        "prevention": [
            "Plant resistant varieties when available",
            "Avoid prolonged leaf wetness",
            "Do not keep cull piles near fields"
        ]
    },
    "Tomato___Leaf_Mold": {
        "name": "Tomato Leaf Mold",
        "description": "Fungal disease causing yellow patches and olive-green mold on tomato leaves.",
        "symptoms": [
            "Pale yellow areas on upper leaf surface",
            "Velvety olive mold on leaf undersides",
            "Defoliation in severe cases"
        ],
        "treatment": [
            "Apply fungicides targeting leaf mold",
            "Improve ventilation in greenhouses and fields",
            "Remove infected leaves"
        ],
        "prevention": [
            "Avoid excessive humidity",
            "Provide adequate spacing",
            "Grow resistant varieties where possible"
        ]
    },
    "Tomato___Septoria_leaf_spot": {
        "name": "Tomato Septoria Leaf Spot",
        "description": "Fungal leaf spot disease on tomato foliage.",
        "symptoms": [
            "Numerous small circular spots with dark borders and gray centers",
            "Heavy leaf drop starting on lower leaves"
        ],
        "treatment": [
            "Use fungicidal sprays",
            "Remove lower infected leaves",
            "Stake plants to reduce humidity"
        ],
        "prevention": [
            "Mulch soil surface",
            "Avoid overhead irrigation",
            "Rotate away from solanaceous crops"
        ]
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "name": "Tomato Two-Spotted Spider Mite Damage",
        "description": "Pest damage from two-spotted spider mites on tomato.",
        "symptoms": [
            "Stippling and bronzing of leaves",
            "Fine webbing on undersides of leaves",
            "Leaf drop under heavy infestations"
        ],
        "treatment": [
            "Apply miticides or insecticidal soaps",
            "Wash leaf undersides with water",
            "Introduce natural predators such as predatory mites"
        ],
        "prevention": [
            "Avoid plant stress and drought conditions",
            "Maintain proper irrigation",
            "Monitor regularly in hot, dry weather"
        ]
    },
    "Tomato___Target_Spot": {
        "name": "Tomato Target Spot",
        "description": "Fungal disease causing target-like lesions on tomato leaves and fruit.",
        "symptoms": [
            "Brown spots with concentric rings on leaves",
            "Fruit lesions often near the stem",
            "Leaf yellowing and drop"
        ],
        "treatment": [
            "Apply appropriate fungicides",
            "Remove infected leaves and fruit",
            "Improve airflow around plants"
        ],
        "prevention": [
            "Practice crop rotation",
            "Avoid dense canopies",
            "Scout fields regularly"
        ]
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": "Viral disease transmitted by whiteflies, causing leaf curling and stunting.",
        "symptoms": [
            "Upward curling of leaves",
            "Leaf yellowing and thickening",
            "Plant stunting and reduced fruit set"
        ],
        "treatment": [
            "No direct cure; remove infected plants",
            "Control whiteflies with insecticides or traps"
        ],
        "prevention": [
            "Use resistant varieties",
            "Install insect screens where possible",
            "Implement aggressive vector control"
        ]
    },
    "Tomato___Tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": "Stable virus affecting tomato, spreading via contact and tools.",
        "symptoms": [
            "Mottled, mosaic patterns on leaves",
            "Leaf distortion and stunting",
            "Reduced fruit quality"
        ],
        "treatment": [
            "No direct cure; remove infected plants",
            "Disinfect tools and hands regularly"
        ],
        "prevention": [
            "Use resistant cultivars",
            "Avoid tobacco use near plants",
            "Maintain strict hygiene in greenhouses"
        ]
    },
    "Tomato___healthy": {
        "name": "Tomato (Healthy)",
        "description": "Healthy tomato foliage with no visible disease.",
        "symptoms": [
            "Deep green leaves",
            "No spots, curling, or mosaic patterns",
            "Vigorous plant growth"
        ],
        "treatment": [],
        "prevention": [
            "Balanced fertilization",
            "Proper watering and staking",
            "Regular disease and pest monitoring"
        ]
    }
}


class DatabaseManager:
    def __init__(self, db_path='plant_diseases.db'):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Initialize the database with necessary tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create diseases table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS diseases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            display_name TEXT,
            description TEXT,
            symptoms TEXT,
            treatment TEXT,
            prevention TEXT,
            crop_type TEXT
        )
        ''')
        
        conn.commit()
        conn.close()

        # Auto-populate database with default disease info if empty
        self.populate_default_diseases()

    def add_disease_info(self, key, info, crop_type='unknown'):
        """Add or update disease information"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Convert lists to JSON strings for storage
        symptoms = json.dumps(info.get('symptoms', []))
        treatment = json.dumps(info.get('treatment', []))
        prevention = json.dumps(info.get('prevention', []))
        
        try:
            cursor.execute('''
            INSERT OR REPLACE INTO diseases 
            (name, display_name, description, symptoms, treatment, prevention, crop_type)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                key,
                info.get('name', key.replace('_', ' ').title()),
                info.get('description', ''),
                symptoms,
                treatment,
                prevention,
                crop_type
            ))
            conn.commit()
            return True
        except Exception as e:
            print(f"Error adding disease info: {e}")
            return False
        finally:
            conn.close()

    def get_disease_info(self, name):
        """Get disease information by name (exact, case-insensitive, or normalized alias)."""
        if not name or not isinstance(name, str):
            return None

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Try exact match first
            cursor.execute('SELECT * FROM diseases WHERE name = ?', (name,))
            row = cursor.fetchone()
            
            # Case-insensitive exact match fallback
            if not row:
                cursor.execute('SELECT * FROM diseases WHERE LOWER(name) = LOWER(?)', (name,))
                row = cursor.fetchone()

            # Dataset-folder alias fallback (e.g., Corn_(maize)___Common_rust_ -> Corn___Common_rust)
            if not row:
                alias_map = {
                    'Cherry_(including_sour)___healthy': 'Cherry___healthy',
                    'Cherry_(including_sour)___Powdery_mildew': 'Cherry___Powdery_mildew',
                    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
                    'Corn_(maize)___Common_rust_': 'Corn___Common_rust',
                    'Corn_(maize)___healthy': 'Corn___healthy',
                    'Corn_(maize)___Northern_Leaf_Blight': 'Corn___Northern_Leaf_Blight',
                }
                canonical = alias_map.get(name)
                if canonical:
                    cursor.execute('SELECT * FROM diseases WHERE name = ?', (canonical,))
                    row = cursor.fetchone()
            
            if row:
                # Safely parse JSON fields, handle None values
                symptoms = json.loads(row[4]) if row[4] else []
                treatment = json.loads(row[5]) if row[5] else []
                prevention = json.loads(row[6]) if row[6] else []
                
                return {
                    'name': row[2] if row[2] else '',  # display_name
                    'description': row[3] if row[3] else '',
                    'symptoms': symptoms,
                    'treatment': treatment,
                    'prevention': prevention,
                    'crop_type': row[7] if row[7] else 'unknown'
                }
            return None
        except Exception as e:
            print(f"Error retrieving disease info: {e}")
            return None
        finally:
            conn.close()

    def populate_from_json(self, json_path='disease_info.json'):
        """Populate database from existing JSON file"""
        if not os.path.exists(json_path):
            print(f"JSON file {json_path} not found.")
            return

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            count = 0
            for key, info in data.items():
                # Infer crop type from key (e.g., 'Apple___Black_rot' -> 'Apple')
                crop_type = key.split('___')[0] if '___' in key else 'unknown'
                
                if self.add_disease_info(key, info, crop_type):
                    count += 1
            
            print(f"Successfully migrated {count} entries to database.")
        except Exception as e:
            print(f"Error migrating data: {e}")

    def sync_from_json_missing(self, json_path='disease_info.json'):
        """Insert any missing disease records from JSON without overwriting existing entries."""
        if not os.path.exists(json_path):
            return 0
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f) or {}
        except Exception as e:
            print(f"Error reading {json_path} for sync: {e}")
            return 0

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        inserted = 0
        try:
            for key, info in data.items():
                if not isinstance(info, dict):
                    continue
                crop_type = key.split('___')[0] if '___' in key else 'unknown'
                cursor.execute(
                    '''
                    INSERT OR IGNORE INTO diseases
                    (name, display_name, description, symptoms, treatment, prevention, crop_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        key,
                        info.get('name', key.replace('_', ' ').title()),
                        info.get('description', ''),
                        json.dumps(info.get('symptoms', [])),
                        json.dumps(info.get('treatment', [])),
                        json.dumps(info.get('prevention', [])),
                        crop_type,
                    ),
                )
                if cursor.rowcount and cursor.rowcount > 0:
                    inserted += 1
            conn.commit()
        except Exception as e:
            print(f"Error syncing missing JSON diseases: {e}")
        finally:
            conn.close()
        return inserted

    def search_diseases(self, query='', crop_type=None, limit=50):
        """Search diseases by name, crop_type, description, or symptoms."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            sql = 'SELECT name, display_name, description, symptoms, treatment, prevention, crop_type FROM diseases'
            clauses = []
            params = []
            if crop_type and str(crop_type).strip().lower() not in ('all', ''):
                clauses.append('LOWER(crop_type) = LOWER(?)')
                params.append(str(crop_type).strip())
            if query and str(query).strip():
                like = f'%{str(query).strip()}%'
                clauses.append('(name LIKE ? OR display_name LIKE ? OR description LIKE ? OR symptoms LIKE ? OR crop_type LIKE ?)')
                params.extend([like, like, like, like, like])
            if clauses:
                sql += ' WHERE ' + ' AND '.join(clauses)
            sql += ' ORDER BY crop_type, display_name LIMIT ?'
            params.append(int(limit))
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            results = []
            for r in rows:
                results.append({
                    'key': r[0],
                    'name': r[1] or r[0],
                    'description': r[2] or '',
                    'symptoms': json.loads(r[3]) if r[3] else [],
                    'treatment': json.loads(r[4]) if r[4] else [],
                    'prevention': json.loads(r[5]) if r[5] else [],
                    'crop_type': r[6] or 'unknown',
                })
            return results
        finally:
            conn.close()

    def populate_default_diseases(self):
        """Populate the database with built-in defaults and sync missing entries from disease_info.json."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute('SELECT COUNT(*) FROM diseases')
            count = cursor.fetchone()[0]
        except Exception as e:
            print(f"Error checking disease table count: {e}")
            conn.close()
            return
        conn.close()

        if count == 0:
            print("Populating disease database with default PlantVillage disease info...")
            added = 0
            for key, info in DEFAULT_DISEASE_INFO.items():
                crop_type = key.split('___')[0] if '___' in key else 'unknown'
                if self.add_disease_info(key, info, crop_type):
                    added += 1
            print(f"Added {added} default disease entries.")

        synced = self.sync_from_json_missing('disease_info.json')
        if synced > 0:
            print(f"Synced {synced} additional disease entries from disease_info.json.")
