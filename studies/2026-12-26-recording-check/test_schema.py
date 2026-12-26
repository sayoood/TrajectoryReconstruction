import re,pgserver,uuid,psycopg
u=open('../../docs/HANDOVER.md').read(); sql=u[u.index('```sql')+6:]; sql=sql[:sql.index('```')]
sql=re.sub(r'CREATE EXTENSION (pg_trgm|cube|earthdistance);','',sql)
import tempfile; db=pgserver.get_server(tempfile.mkdtemp(dir='.')); c=psycopg.connect(db.get_uri(),autocommit=True); c.execute(sql); print('schema ok',c.execute("select count(*) from information_schema.tables where table_schema='public'").fetchone())
def bad(q,*a):
    try: c.execute(q,a); print('ACCEPTED (wrong):',q[:70])
    except psycopg.Error as e: print('refused as intended:',type(e).__name__)
c.execute("insert into channel(name,priority) values('x',1)"); bad("update channel set rights_status='permission' where name='x'"); c.execute("update channel set rights_status='permission',rights_evidence='mail',approved_by='PI',approved_on=current_date where name='x'")
s=uuid.uuid4(); c.execute("insert into source_file(id,kind,external_id,name,state,sha256) values(%s,'own','a','a','verified',%s)",(s,'0'*64)); bad("insert into source_file(id,kind,external_id,name,state,sha256) values(%s,'own','b','b','verified',%s)",uuid.uuid4(),'0'*64)
c.execute("insert into measurement(id,source_id,state) values('m',%s,'queued')",(s,)); r=uuid.uuid4(); q="insert into run(id,measurement_id,pipeline,code_version,config_sha,input_sha,state) values(%s,'m','own','v1',%s,%s,'processing')"; c.execute(q,(r,'1'*64,'0'*64)); bad(q,uuid.uuid4(),'1'*64,'0'*64)
import json; v=lambda n:json.dumps([1.]+[0.]*(n-1)); c.execute("insert into segment(run_id,t0_s,t1_s,caption_en,caption_de,text_vec,image_vec) values(%s,0,30,'roundabout at night','Kreisverkehr bei Nacht',%s,%s)",(r,v(1024),v(1152)))
print(c.execute("select caption_de, text_vec <=> %s::vector from segment where fts @@ plainto_tsquery('simple','kreisverkehr')",(v(1024),)).fetchone()); print(c.execute("insert into job(measurement_id,stage) values('m','solve') returning state").fetchone(), c.execute("select id from job where state='waiting' for update skip locked limit 1").fetchone())
c.close(); db.cleanup()
