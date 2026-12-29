CREATE TABLE IF NOT EXISTS customers(id text PRIMARY KEY);
CREATE TABLE IF NOT EXISTS products(id bigint PRIMARY KEY);
CREATE TABLE IF NOT EXISTS sessions(customer text REFERENCES customers, visit int, PRIMARY KEY(customer,visit));
CREATE TABLE IF NOT EXISTS events(customer text, visit int, ordinal int, epoch bigint NOT NULL, action int NOT NULL, product bigint REFERENCES products, price numeric(12,2),brand text,category text,sim_channel int CHECK(sim_channel BETWEEN 0 AND 2),PRIMARY KEY(customer,ordinal),FOREIGN KEY(customer,visit) REFERENCES sessions);
CREATE INDEX IF NOT EXISTS events_time ON events(customer,epoch);
CREATE TABLE IF NOT EXISTS stores(id int PRIMARY KEY,sim_name text NOT NULL);
CREATE TABLE IF NOT EXISTS inventory(customer text REFERENCES customers,store int REFERENCES stores,product bigint REFERENCES products,sim_stock int CHECK(sim_stock>=0),sim_km int,sim_near boolean,sim_pickup boolean,preferred boolean,PRIMARY KEY(customer,store,product));
CREATE INDEX IF NOT EXISTS stock_search ON inventory(product,sim_stock);
CREATE TABLE IF NOT EXISTS promotions(customer text PRIMARY KEY REFERENCES customers,sim_discount int,sim_eligible boolean);
CREATE TABLE IF NOT EXISTS journeys(customer text PRIMARY KEY REFERENCES customers,features jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS versions(id text PRIMARY KEY,experiment text NOT NULL,metrics jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS predictions(id bigserial PRIMARY KEY,customer text REFERENCES customers,model text REFERENCES versions,result jsonb,created timestamptz DEFAULT now());
CREATE INDEX IF NOT EXISTS pred_history ON predictions(customer,created DESC);
CREATE TABLE IF NOT EXISTS recommendations(prediction bigint PRIMARY KEY REFERENCES predictions,reason text);
CREATE TABLE IF NOT EXISTS explanations(id bigserial PRIMARY KEY,customer text REFERENCES customers,model text REFERENCES versions,result jsonb,created timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS scenarios(customer text PRIMARY KEY REFERENCES customers,sim_override jsonb NOT NULL);

CREATE TABLE IF NOT EXISTS journey_context(customer text PRIMARY KEY REFERENCES customers,extra jsonb NOT NULL);
