from measure69 import *
def plan(data,name,n,tol):
    return ' '.join(map(str,(name,n,float(16*F(data['energy_exact'])-7054),float(256*F(data['full_residual_squared_exact'])),tol)))+'\n'
def initial(w,nt):
    (w/'plan.txt').write_text(''.join(plan(OLD,tag,n,1.e-8) for tag,n in [('joint',447768),('separate',444254),('retained',177616)]))
    run(w/'solve',w/'joint',nt,w/'plan.txt')
    for tag in ('joint','separate','retained'):report(w,tag)
def refine(w,nt):
    data=report(w,'joint')
    for tag in ('iteration','final'):
        (w/(tag+'.txt')).write_text(plan(data,tag,447768,1.e-9))
        run(w/'solve',w/'joint',nt,w/(tag+'.txt'))
        obj=report(w,tag)
        assert obj['full_residual']<=data['full_residual']+1.e-12
        data=obj
    return data
if __name__=='__main__':refine(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
