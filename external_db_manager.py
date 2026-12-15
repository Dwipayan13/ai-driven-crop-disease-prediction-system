"""
External Database Manager
Handles import/export of database from external sources (JSON, CSV, API)
"""

import json
import csv
import os
import requests
from typing import Dict, Optional
from database_manager import DatabaseManager

class ExternalDatabaseManager:
    """Manages external database operations"""
    
    def __init__(self, db_manager: DatabaseManager = None):
        self.db_manager = db_manager or DatabaseManager()
    
    def export_to_json(self, output_path: str = 'exported_disease_data.json') -> bool:
        """Export all disease data to JSON file"""
        try:
            import sqlite3
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM diseases')
            rows = cursor.fetchall()
            
            # Get column names
            columns = [description[0] for description in cursor.description]
            
            # Convert to dictionary
            data = {}
            for row in rows:
                disease_dict = {}
                for i, col in enumerate(columns):
                    if col in ['symptoms', 'treatment', 'prevention']:
                        # Parse JSON strings
                        try:
                            disease_dict[col] = json.loads(row[i]) if row[i] else []
                        except:
                            disease_dict[col] = row[i] if row[i] else []
                    else:
                        disease_dict[col] = row[i]
                
                # Use name as key
                disease_name = row[columns.index('name')]
                data[disease_name] = {
                    'name': disease_dict.get('display_name', disease_name),
                    'description': disease_dict.get('description', ''),
                    'symptoms': disease_dict.get('symptoms', []),
                    'treatment': disease_dict.get('treatment', []),
                    'prevention': disease_dict.get('prevention', []),
                    'crop_type': disease_dict.get('crop_type', 'unknown')
                }
            
            conn.close()
            
            # Write to JSON file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            
            print(f"Successfully exported {len(data)} diseases to {output_path}")
            return True
            
        except Exception as e:
            print(f"Error exporting to JSON: {e}")
            return False
    
    def import_from_json(self, json_path: str, update_existing: bool = True) -> int:
        """Import disease data from JSON file"""
        try:
            if not os.path.exists(json_path):
                print(f"JSON file not found: {json_path}")
                return 0
            
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            count = 0
            for key, info in data.items():
                if not update_existing and self.db_manager.get_disease_info(key) is not None:
                    continue
                crop_type = info.get('crop_type', 'unknown')
                if not crop_type or crop_type == 'unknown':
                    # Try to infer from key
                    crop_type = key.split('___')[0] if '___' in key else 'unknown'
                
                if self.db_manager.add_disease_info(key, info, crop_type):
                    count += 1
            
            print(f"Successfully imported {count} diseases from {json_path}")
            return count
            
        except Exception as e:
            print(f"Error importing from JSON: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def export_to_csv(self, output_path: str = 'exported_disease_data.csv') -> bool:
        """Export all disease data to CSV file"""
        try:
            import sqlite3
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM diseases')
            rows = cursor.fetchall()
            
            # Get column names
            columns = [description[0] for description in cursor.description]
            
            # Write to CSV
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                
                for row in rows:
                    # Convert JSON strings to readable format
                    csv_row = []
                    for i, val in enumerate(row):
                        if columns[i] in ['symptoms', 'treatment', 'prevention']:
                            try:
                                parsed = json.loads(val) if val else []
                                csv_row.append('; '.join(parsed) if isinstance(parsed, list) else str(parsed))
                            except:
                                csv_row.append(str(val) if val else '')
                        else:
                            csv_row.append(str(val) if val else '')
                    writer.writerow(csv_row)
            
            conn.close()
            
            print(f"Successfully exported {len(rows)} diseases to {output_path}")
            return True
            
        except Exception as e:
            print(f"Error exporting to CSV: {e}")
            return False
    
    def import_from_csv(self, csv_path: str, update_existing: bool = True) -> int:
        """Import disease data from CSV file"""
        try:
            if not os.path.exists(csv_path):
                print(f"CSV file not found: {csv_path}")
                return 0
            
            count = 0
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                for row in reader:
                    disease_name = row.get('name', '')
                    if not disease_name:
                        continue
                    if not update_existing and self.db_manager.get_disease_info(disease_name) is not None:
                        continue

                    # Parse symptoms, treatment, prevention from CSV format
                    disease_info = {
                        'name': row.get('display_name') or disease_name,
                        'description': row.get('description', ''),
                        'symptoms': row.get('symptoms', '').split('; ') if row.get('symptoms') else [],
                        'treatment': row.get('treatment', '').split('; ') if row.get('treatment') else [],
                        'prevention': row.get('prevention', '').split('; ') if row.get('prevention') else []
                    }
                    
                    crop_type = row.get('crop_type') or 'unknown'
                    
                    if self.db_manager.add_disease_info(disease_name, disease_info, crop_type):
                        count += 1
            
            print(f"Successfully imported {count} diseases from {csv_path}")
            return count
            
        except Exception as e:
            print(f"Error importing from CSV: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def fetch_from_url(self, url: str, format: str = 'json') -> Optional[Dict]:
        """Fetch disease data from external URL"""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            if format.lower() == 'json':
                return response.json()
            else:
                return {'data': response.text}
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching from URL: {e}")
            return None
    
    def import_from_url(self, url: str, format: str = 'json', prefetched_data: Optional[Dict] = None) -> int:
        """Import disease data from external URL"""
        try:
            data = prefetched_data if prefetched_data is not None else self.fetch_from_url(url, format)
            
            if data is None:
                return 0
            
            if format.lower() == 'json':
                count = 0
                for key, info in data.items():
                    crop_type = info.get('crop_type', 'unknown')
                    if not crop_type or crop_type == 'unknown':
                        crop_type = key.split('___')[0] if '___' in key else 'unknown'
                    
                    if self.db_manager.add_disease_info(key, info, crop_type):
                        count += 1
                
                print(f"Successfully imported {count} diseases from URL")
                return count
            else:
                print("Only JSON format is supported for URL imports")
                return 0
                
        except Exception as e:
            print(f"Error importing from URL: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def sync_with_external(self, url: str, format: str = 'json') -> Dict:
        """Sync database with external source"""
        try:
            data = self.fetch_from_url(url, format)
            
            if data is None:
                return {'success': False, 'message': 'Failed to fetch data from URL'}
            
            imported = self.import_from_url(url, format, prefetched_data=data)
            
            return {
                'success': True,
                'imported': imported,
                'message': f'Successfully synced {imported} diseases'
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error syncing: {str(e)}'
            }
    
    def get_database_stats(self) -> Dict:
        """Get statistics about the database"""
        try:
            import sqlite3
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            # Total diseases
            cursor.execute('SELECT COUNT(*) FROM diseases')
            total = cursor.fetchone()[0]
            
            # Diseases by crop type
            cursor.execute('SELECT crop_type, COUNT(*) FROM diseases GROUP BY crop_type')
            by_crop = dict(cursor.fetchall())
            
            # Healthy vs diseased
            cursor.execute("SELECT COUNT(*) FROM diseases WHERE name LIKE '%healthy%'")
            healthy = cursor.fetchone()[0]
            diseased = total - healthy
            
            conn.close()
            
            return {
                'total_diseases': total,
                'healthy_count': healthy,
                'diseased_count': diseased,
                'by_crop_type': by_crop
            }
            
        except Exception as e:
            print(f"Error getting database stats: {e}")
            return {}


def main():
    """CLI interface for external database operations"""
    import argparse
    
    parser = argparse.ArgumentParser(description='External Database Manager')
    parser.add_argument('action', choices=['export_json', 'export_csv', 'import_json', 'import_csv', 'import_url', 'sync', 'stats'],
                       help='Action to perform')
    parser.add_argument('--file', '-f', help='File path for import/export')
    parser.add_argument('--url', '-u', help='URL for import/sync')
    parser.add_argument('--format', '-fmt', default='json', choices=['json', 'csv'],
                       help='File format (default: json)')
    
    args = parser.parse_args()
    
    manager = ExternalDatabaseManager()
    
    if args.action == 'export_json':
        output = args.file or 'exported_disease_data.json'
        manager.export_to_json(output)
    
    elif args.action == 'export_csv':
        output = args.file or 'exported_disease_data.csv'
        manager.export_to_csv(output)
    
    elif args.action == 'import_json':
        if not args.file:
            print("Error: --file required for import_json")
            return
        manager.import_from_json(args.file)
    
    elif args.action == 'import_csv':
        if not args.file:
            print("Error: --file required for import_csv")
            return
        manager.import_from_csv(args.file)
    
    elif args.action == 'import_url':
        if not args.url:
            print("Error: --url required for import_url")
            return
        manager.import_from_url(args.url, args.format)
    
    elif args.action == 'sync':
        if not args.url:
            print("Error: --url required for sync")
            return
        result = manager.sync_with_external(args.url, args.format)
        print(result)
    
    elif args.action == 'stats':
        stats = manager.get_database_stats()
        print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()

