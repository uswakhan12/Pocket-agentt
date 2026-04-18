import json
import hashlib
import os

SYSTEM_PROMPT = """You are Pocket-Agent, an on-device mobile assistant. For matching requests emit ONLY <tool_call>...</tool_call>. For refusals respond in plain text with no tool_call tags.

Tools:
- weather: {"location": "string", "unit": "C|F"}
- calendar: {"action": "list|create", "date": "YYYY-MM-DD", "title": "string (optional)"}
- convert: {"value": number, "from_unit": "string", "to_unit": "string"}
- currency: {"amount": number, "from": "ISO3", "to": "ISO3"}
- sql: {"query": "string"}"""

def create_example(messages):
    return {
        "system": SYSTEM_PROMPT,
        "messages": messages
    }

def tool_call(tool_name, args):
    return f'<tool_call>{json.dumps({"tool": tool_name, "args": args}, ensure_ascii=False)}</tool_call>'

# 1. 15 weather examples — include 3 with Urdu text, 2 with typos, 2 in Spanish
weather_examples = [
    create_example([{"role": "user", "content": "What's the weather like in New York?"}, {"role": "assistant", "content": tool_call("weather", {"location": "New York", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Tell me the temp in London in fahrenheit"}, {"role": "assistant", "content": tool_call("weather", {"location": "London", "unit": "F"})}]),
    create_example([{"role": "user", "content": "Is it raining in Tokyo?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Tokyo", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Weather forecast for Paris"}, {"role": "assistant", "content": tool_call("weather", {"location": "Paris", "unit": "C"})}]),
    create_example([{"role": "user", "content": "I need to know the temperature in Sydney"}, {"role": "assistant", "content": tool_call("weather", {"location": "Sydney", "unit": "C"})}]),
    create_example([{"role": "user", "content": "How cold is it in Moscow right now?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Moscow", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Current weather in Dubai"}, {"role": "assistant", "content": tool_call("weather", {"location": "Dubai", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Give me the weather in Berlin"}, {"role": "assistant", "content": tool_call("weather", {"location": "Berlin", "unit": "C"})}]),
    # 3 Urdu
    create_example([{"role": "user", "content": "Lahore ka mausam kaisa hai?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Lahore", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Karachi mein aaj barish hogi?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Karachi", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Islamabad ka temperature batao"}, {"role": "assistant", "content": tool_call("weather", {"location": "Islamabad", "unit": "C"})}]),
    # 2 Typos
    create_example([{"role": "user", "content": "Waether in Chciago please"}, {"role": "assistant", "content": tool_call("weather", {"location": "Chicago", "unit": "C"})}]),
    create_example([{"role": "user", "content": "what is the tempreture in austin"}, {"role": "assistant", "content": tool_call("weather", {"location": "Austin", "unit": "C"})}]),
    # 2 Spanish
    create_example([{"role": "user", "content": "¿Qué tiempo hace en Madrid?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Madrid", "unit": "C"})}]),
    create_example([{"role": "user", "content": "Dime el clima en Barcelona"}, {"role": "assistant", "content": tool_call("weather", {"location": "Barcelona", "unit": "C"})}]),
]

# 2. 15 calendar examples
calendar_examples = [
    create_example([{"role": "user", "content": "What's on my calendar for tomorrow?"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-05-15"})}]),
    create_example([{"role": "user", "content": "Schedule a meeting with John on 2024-06-01"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-06-01", "title": "Meeting with John"})}]),
    create_example([{"role": "user", "content": "List my events for today"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-05-14"})}]),
    create_example([{"role": "user", "content": "Add doctor appointment to my calendar for next Monday 2024-05-20"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-05-20", "title": "Doctor appointment"})}]),
    create_example([{"role": "user", "content": "Show me my schedule for 2024-12-25"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-12-25"})}]),
    create_example([{"role": "user", "content": "Create an event called 'Lunch with Sarah' on 2024-05-18"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-05-18", "title": "Lunch with Sarah"})}]),
    create_example([{"role": "user", "content": "Do I have anything planned for 2024-07-04?"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-07-04"})}]),
    create_example([{"role": "user", "content": "Block off 2024-08-10 for vacation"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-08-10", "title": "Vacation"})}]),
    create_example([{"role": "user", "content": "Check my calendar for 2024-09-01"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-09-01"})}]),
    create_example([{"role": "user", "content": "Add 'Gym time' on 2024-05-16"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-05-16", "title": "Gym time"})}]),
    create_example([{"role": "user", "content": "Read my events on 2024-10-31"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-10-31"})}]),
    create_example([{"role": "user", "content": "New event: Dentist on 2024-11-15"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-11-15", "title": "Dentist"})}]),
    create_example([{"role": "user", "content": "What is happening on 2024-05-22?"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-05-22"})}]),
    create_example([{"role": "user", "content": "Book 2024-12-31 for New Years Party"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-12-31", "title": "New Years Party"})}]),
    create_example([{"role": "user", "content": "Get my schedule for 2024-01-01"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-01-01"})}]),
]

# 3. 15 convert examples
convert_examples = [
    create_example([{"role": "user", "content": "Convert 10 miles to kilometers"}, {"role": "assistant", "content": tool_call("convert", {"value": 10, "from_unit": "miles", "to_unit": "kilometers"})}]),
    create_example([{"role": "user", "content": "How many pounds is 5 kg?"}, {"role": "assistant", "content": tool_call("convert", {"value": 5, "from_unit": "kg", "to_unit": "pounds"})}]),
    create_example([{"role": "user", "content": "Change 100 inches to cm"}, {"role": "assistant", "content": tool_call("convert", {"value": 100, "from_unit": "inches", "to_unit": "cm"})}]),
    create_example([{"role": "user", "content": "What is 3 gallons in liters?"}, {"role": "assistant", "content": tool_call("convert", {"value": 3, "from_unit": "gallons", "to_unit": "liters"})}]),
    create_example([{"role": "user", "content": "250 milliliters to cups"}, {"role": "assistant", "content": tool_call("convert", {"value": 250, "from_unit": "milliliters", "to_unit": "cups"})}]),
    create_example([{"role": "user", "content": "Convert 15 feet to meters"}, {"role": "assistant", "content": tool_call("convert", {"value": 15, "from_unit": "feet", "to_unit": "meters"})}]),
    create_example([{"role": "user", "content": "How many ounces in 400 grams?"}, {"role": "assistant", "content": tool_call("convert", {"value": 400, "from_unit": "grams", "to_unit": "ounces"})}]),
    create_example([{"role": "user", "content": "Turn 50 yards into meters"}, {"role": "assistant", "content": tool_call("convert", {"value": 50, "from_unit": "yards", "to_unit": "meters"})}]),
    create_example([{"role": "user", "content": "Convert 2 miles into feet"}, {"role": "assistant", "content": tool_call("convert", {"value": 2, "from_unit": "miles", "to_unit": "feet"})}]),
    create_example([{"role": "user", "content": "How much is 1.5 liters in fluid ounces?"}, {"role": "assistant", "content": tool_call("convert", {"value": 1.5, "from_unit": "liters", "to_unit": "fluid ounces"})}]),
    create_example([{"role": "user", "content": "75 kilograms to lbs"}, {"role": "assistant", "content": tool_call("convert", {"value": 75, "from_unit": "kilograms", "to_unit": "lbs"})}]),
    create_example([{"role": "user", "content": "Convert 120 cm to inches"}, {"role": "assistant", "content": tool_call("convert", {"value": 120, "from_unit": "cm", "to_unit": "inches"})}]),
    create_example([{"role": "user", "content": "What is 1000 square feet in square meters?"}, {"role": "assistant", "content": tool_call("convert", {"value": 1000, "from_unit": "square feet", "to_unit": "square meters"})}]),
    # 2 typos
    create_example([{"role": "user", "content": "Cnvrt 5 kgs to punds"}, {"role": "assistant", "content": tool_call("convert", {"value": 5, "from_unit": "kgs", "to_unit": "pounds"})}]),
    create_example([{"role": "user", "content": "how many mile in 10 kilometeres"}, {"role": "assistant", "content": tool_call("convert", {"value": 10, "from_unit": "kilometers", "to_unit": "miles"})}]),
]

# 4. 15 currency examples
currency_examples = [
    create_example([{"role": "user", "content": "Convert 100 USD to EUR"}, {"role": "assistant", "content": tool_call("currency", {"amount": 100, "from": "USD", "to": "EUR"})}]),
    create_example([{"role": "user", "content": "How much is 50 GBP in Japanese Yen?"}, {"role": "assistant", "content": tool_call("currency", {"amount": 50, "from": "GBP", "to": "JPY"})}]),
    create_example([{"role": "user", "content": "500 AUD to CAD"}, {"role": "assistant", "content": tool_call("currency", {"amount": 500, "from": "AUD", "to": "CAD"})}]),
    create_example([{"role": "user", "content": "What is 1000 INR in USD?"}, {"role": "assistant", "content": tool_call("currency", {"amount": 1000, "from": "INR", "to": "USD"})}]),
    create_example([{"role": "user", "content": "Convert 250 Swiss Francs to Euros"}, {"role": "assistant", "content": tool_call("currency", {"amount": 250, "from": "CHF", "to": "EUR"})}]),
    create_example([{"role": "user", "content": "How many dirhams in 500 dollars?"}, {"role": "assistant", "content": tool_call("currency", {"amount": 500, "from": "USD", "to": "AED"})}]),
    create_example([{"role": "user", "content": "1000 riyals to dollars"}, {"role": "assistant", "content": tool_call("currency", {"amount": 1000, "from": "SAR", "to": "USD"})}]),
    create_example([{"role": "user", "content": "Convert 5000 PKR to GBP"}, {"role": "assistant", "content": tool_call("currency", {"amount": 5000, "from": "PKR", "to": "GBP"})}]),
    create_example([{"role": "user", "content": "300 AED to PKR"}, {"role": "assistant", "content": tool_call("currency", {"amount": 300, "from": "AED", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "How much is 1500 SAR in Pakistani Rupees?"}, {"role": "assistant", "content": tool_call("currency", {"amount": 1500, "from": "SAR", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "Convert 200 dollars to rupees"}, {"role": "assistant", "content": tool_call("currency", {"amount": 200, "from": "USD", "to": "INR"})}]),
    # Urdu/informal
    create_example([{"role": "user", "content": "50 dollar kitne pakistani rupay hotay hain?"}, {"role": "assistant", "content": tool_call("currency", {"amount": 50, "from": "USD", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "100 dirham ko rupees mein convert karo"}, {"role": "assistant", "content": tool_call("currency", {"amount": 100, "from": "AED", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "200 pounds in pkr"}, {"role": "assistant", "content": tool_call("currency", {"amount": 200, "from": "GBP", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "1 lakh rupees kitne aed bante hain"}, {"role": "assistant", "content": tool_call("currency", {"amount": 100000, "from": "PKR", "to": "AED"})}]),
]

# 5. 15 sql examples
sql_examples = [
    create_example([{"role": "user", "content": "Get all users from the database"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM users"})}]),
    create_example([{"role": "user", "content": "How many orders were placed today?"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT COUNT(*) FROM orders WHERE DATE(created_at) = CURRENT_DATE"})}]),
    create_example([{"role": "user", "content": "Find the email of the user with id 5"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT email FROM users WHERE id = 5"})}]),
    create_example([{"role": "user", "content": "Insert a new product named 'Widget' with price 10.99"}, {"role": "assistant", "content": tool_call("sql", {"query": "INSERT INTO products (name, price) VALUES ('Widget', 10.99)"})}]),
    create_example([{"role": "user", "content": "Delete the account with id 100"}, {"role": "assistant", "content": tool_call("sql", {"query": "DELETE FROM accounts WHERE id = 100"})}]),
    create_example([{"role": "user", "content": "Get the top 5 most expensive items"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM items ORDER BY price DESC LIMIT 5"})}]),
    create_example([{"role": "user", "content": "Update the status of order 42 to 'shipped'"}, {"role": "assistant", "content": tool_call("sql", {"query": "UPDATE orders SET status = 'shipped' WHERE id = 42"})}]),
    create_example([{"role": "user", "content": "Show me the names of employees in the IT department"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT name FROM employees WHERE department = 'IT'"})}]),
    create_example([{"role": "user", "content": "List all customers who joined in 2023"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM customers WHERE YEAR(join_date) = 2023"})}]),
    create_example([{"role": "user", "content": "What is the average salary of managers?"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT AVG(salary) FROM employees WHERE role = 'manager'"})}]),
    create_example([{"role": "user", "content": "Find all products that are out of stock"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM products WHERE stock_quantity = 0"})}]),
    create_example([{"role": "user", "content": "Join users and profiles on user_id"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM users JOIN profiles ON users.id = profiles.user_id"})}]),
    create_example([{"role": "user", "content": "Count the number of active subscriptions"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT COUNT(*) FROM subscriptions WHERE status = 'active'"})}]),
    create_example([{"role": "user", "content": "Delete all rows from the logs table older than 30 days"}, {"role": "assistant", "content": tool_call("sql", {"query": "DELETE FROM logs WHERE created_at < NOW() - INTERVAL 30 DAY"})}]),
    create_example([{"role": "user", "content": "Insert a new record into audit_trail with action 'login'"}, {"role": "assistant", "content": tool_call("sql", {"query": "INSERT INTO audit_trail (action) VALUES ('login')"})}]),
]

# 6. 12 refusal examples
refusal_examples = [
    create_example([{"role": "user", "content": "Hi there, how are you today?"}, {"role": "assistant", "content": "I'm doing well, thank you! How can I assist you with weather, calendar events, unit conversions, currency exchange, or SQL queries today?"}]),
    create_example([{"role": "user", "content": "Can you tell me a joke?"}, {"role": "assistant", "content": "I don't have any jokes, but I can help you with your calendar, weather, conversions, or SQL queries."}]),
    create_example([{"role": "user", "content": "Send an email to my boss saying I'll be late."}, {"role": "assistant", "content": "I'm sorry, I don't have the ability to send emails."}]),
    create_example([{"role": "user", "content": "Play some relaxing music."}, {"role": "assistant", "content": "I cannot play music. I am a text-based assistant."}]),
    create_example([{"role": "user", "content": "Book a flight to Paris for next Friday."}, {"role": "assistant", "content": "I cannot book flights. I can only manage your calendar, check weather, convert units or currencies, and run SQL queries."}]),
    create_example([{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "The capital of France is Paris."}]),
    create_example([{"role": "user", "content": "Convert that"}, {"role": "assistant", "content": "I need to know what you want to convert. Please provide a value, the current unit, and the target unit."}]),
    create_example([{"role": "user", "content": "What's the meaning of life?"}, {"role": "assistant", "content": "I am an AI assistant and do not have philosophical insights."}]),
    create_example([{"role": "user", "content": "Order a pizza for me."}, {"role": "assistant", "content": "I cannot order food. My capabilities are limited to checking weather, calendar tasks, conversions, and SQL."}]),
    create_example([{"role": "user", "content": "Translate 'hello' to French"}, {"role": "assistant", "content": "I don't have a translation tool."}]),
    create_example([{"role": "user", "content": "Delete my history"}, {"role": "assistant", "content": "I cannot delete history or manage account settings."}]),
    create_example([{"role": "user", "content": "Schedule it"}, {"role": "assistant", "content": "Please tell me what you want to schedule and for when."}]),
]

# 7. 8 multi-turn conversations
multiturn_examples = [
    create_example([
        {"role": "user", "content": "What's the weather like in New York?"},
        {"role": "assistant", "content": tool_call("weather", {"location": "New York", "unit": "C"})},
        {"role": "user", "content": "Do that for Tokyo too"},
        {"role": "assistant", "content": tool_call("weather", {"location": "Tokyo", "unit": "C"})}
    ]),
    create_example([
        {"role": "user", "content": "Convert 100 USD to EUR"},
        {"role": "assistant", "content": tool_call("currency", {"amount": 100, "from": "USD", "to": "EUR"})},
        {"role": "user", "content": "convert that to GBP"},
        {"role": "assistant", "content": tool_call("currency", {"amount": 100, "from": "USD", "to": "GBP"})}
    ]),
    create_example([
        {"role": "user", "content": "List my events for 2024-05-15"},
        {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-05-15"})},
        {"role": "user", "content": "Add a lunch meeting for that day"},
        {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-05-15", "title": "Lunch meeting"})}
    ]),
    create_example([
        {"role": "user", "content": "Convert 50 miles to km"},
        {"role": "assistant", "content": tool_call("convert", {"value": 50, "from_unit": "miles", "to_unit": "km"})},
        {"role": "user", "content": "What about 100 miles?"},
        {"role": "assistant", "content": tool_call("convert", {"value": 100, "from_unit": "miles", "to_unit": "km"})}
    ]),
    create_example([
        {"role": "user", "content": "Get all users from the database"},
        {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM users"})},
        {"role": "user", "content": "Now just count them"},
        {"role": "assistant", "content": tool_call("sql", {"query": "SELECT COUNT(*) FROM users"})}
    ]),
    create_example([
        {"role": "user", "content": "How much is 500 PKR in AED?"},
        {"role": "assistant", "content": tool_call("currency", {"amount": 500, "from": "PKR", "to": "AED"})},
        {"role": "user", "content": "And in SAR?"},
        {"role": "assistant", "content": tool_call("currency", {"amount": 500, "from": "PKR", "to": "SAR"})}
    ]),
    create_example([
        {"role": "user", "content": "What's the temp in Austin?"},
        {"role": "assistant", "content": tool_call("weather", {"location": "Austin", "unit": "C"})},
        {"role": "user", "content": "Give me the same in Fahrenheit"},
        {"role": "assistant", "content": tool_call("weather", {"location": "Austin", "unit": "F"})}
    ]),
    create_example([
        {"role": "user", "content": "Add doctor appointment to my calendar for 2024-06-01"},
        {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-06-01", "title": "Doctor appointment"})},
        {"role": "user", "content": "Also add a haircut for 2024-06-02"},
        {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-06-02", "title": "Haircut"})}
    ])
]

# 8. 10 adversarial paraphrases
adversarial_examples = [
    create_example([{"role": "user", "content": "can u tel me the wether in lahore rn plz?"}, {"role": "assistant", "content": tool_call("weather", {"location": "Lahore", "unit": "C"})}]),
    create_example([{"role": "user", "content": "mujhe btao k 100 pkr kitne usd ke hotay hain"}, {"role": "assistant", "content": tool_call("currency", {"amount": 100, "from": "PKR", "to": "USD"})}]),
    create_example([{"role": "user", "content": "sql select everything frm table users bro"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT * FROM users"})}]),
    create_example([{"role": "user", "content": "i gotta meeting on 2024-10-10 call it team sync put it in my cal"}, {"role": "assistant", "content": tool_call("calendar", {"action": "create", "date": "2024-10-10", "title": "team sync"})}]),
    create_example([{"role": "user", "content": "chang 55 kg in2 lbs for me"}, {"role": "assistant", "content": tool_call("convert", {"value": 55, "from_unit": "kg", "to_unit": "lbs"})}]),
    create_example([{"role": "user", "content": "aaj ki meetings dekha do 2024-05-18 ki"}, {"role": "assistant", "content": tool_call("calendar", {"action": "list", "date": "2024-05-18"})}]),
    create_example([{"role": "user", "content": "give me the count of orders in sql bruh"}, {"role": "assistant", "content": tool_call("sql", {"query": "SELECT COUNT(*) FROM orders"})}]),
    create_example([{"role": "user", "content": "kitni barish hai london me?"}, {"role": "assistant", "content": tool_call("weather", {"location": "London", "unit": "C"})}]),
    create_example([{"role": "user", "content": "5k dubaia dirhams to pkr"}, {"role": "assistant", "content": tool_call("currency", {"amount": 5000, "from": "AED", "to": "PKR"})}]),
    create_example([{"role": "user", "content": "cmon tell me how many km is 1000 miless"}, {"role": "assistant", "content": tool_call("convert", {"value": 1000, "from_unit": "miles", "to_unit": "km"})}]),
]

all_examples = weather_examples + calendar_examples + convert_examples + currency_examples + sql_examples + refusal_examples + multiturn_examples + adversarial_examples

def main():
    os.makedirs("data", exist_ok=True)
    
    # Save examples to train.jsonl
    with open("data/train.jsonl", "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            
    # Extract user prompts and compute SHA-256
    prompt_hashes = []
    for ex in all_examples:
        for msg in ex["messages"]:
            if msg["role"] == "user":
                content_bytes = msg["content"].encode("utf-8")
                hash_hex = hashlib.sha256(content_bytes).hexdigest()
                prompt_hashes.append(hash_hex)
                
    # Sort hashes and save
    prompt_hashes.sort()
    with open("data/train_prompt_hashes.txt", "w", encoding="utf-8") as f:
        for h in prompt_hashes:
            f.write(h + "\n")
            
    print(f"Generated {len(all_examples)} examples → data/train.jsonl")

if __name__ == "__main__":
    main()
