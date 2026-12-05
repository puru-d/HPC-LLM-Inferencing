// Build the editable deck with the supplied Artifact Tool runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';

const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const runtime=process.env.RUNTIME_NODE_MODULES;
const skill=process.env.PRESENTATIONS_SKILL_DIR;
if(!runtime||!skill||!process.env.RUNTIME_PYTHON)throw new Error('Set RUNTIME_NODE_MODULES, RUNTIME_PYTHON and PRESENTATIONS_SKILL_DIR to the supplied presentation runtime.');
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation,resolvePresentationFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const font=resolvePresentationFont({fontFamily:'Arial',availableFonts:['Arial']});
const content=JSON.parse(await fs.readFile(path.join(ROOT,'output/presentation/deck_content.json'),'utf8'));
const temporary=path.join(ROOT,'tmp/presentation-build');
const previews=path.join(temporary,'artifact-previews');
await fs.mkdir(previews,{recursive:true});
const deck=Presentation.create({slideSize:{width:1280,height:720}});
deck.theme.defaultFont=font;
const C={ink:'#183747',muted:'#48616F',line:'#CCD7DE',header:'#EDF2F5',white:'#FFFFFF'};
const tableSlides=[];

function text(slide,name,value,x,y,width,height,size=26,bold=false,color=C.ink){
 const shape=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width,height},fill:'none',line:{fill:'none',width:0}});
 shape.text=value;
 shape.text.style={typeface:font,fontSize:size,bold,color,autoFit:'none',alignment:'left',verticalAlignment:'top',insets:0};
 return shape;
}
function table(slide,values,x,y,width,height,columnWidths,size=24){
 const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,columnWidths,values});
 t.borders.assign({style:'solid',fill:C.line,width:.6});
 for(let r=0;r<values.length;r++){
  t.rows[r].height=height/values.length;
  for(let c=0;c<values[0].length;c++){
   const cell=t.getCell(r,c);cell.fill=r===0?C.header:C.white;
   cell.text.style={typeface:font,fontSize:size,bold:r===0,color:C.ink,autoFit:'none'};
  }
 }
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{left:12,right:12,top:5,bottom:5}});
 return t;
}
async function figure(slide,item,x=60,y=130,width=1160,height=360){
 const bytes=await fs.readFile(path.join(ROOT,item.figure));
 const digest=crypto.createHash('sha256').update(bytes).digest('hex');
 if(digest!==item.figure_sha256)throw new Error('Source figure changed: '+item.figure);
 slide.images.add({blob:new Uint8Array(bytes),contentType:'image/png',alt:item.title+'; original report figure',fit:'contain',position:{left:x,top:y,width,height}});
}
function tableFooter(slide,item){
 text(slide,'result',item.takeaway,60,665,1110,36,24,true);
}
for(const item of content.slides){
 const slide=deck.slides.add();slide.background.fill=C.white;
 const n=item.number;
 if(item.kind==='cover'){
  text(slide,'project',item.subtitle,60,65,1160,45,28);
  text(slide,'title',item.title,60,180,1160,175,60,true);
  text(slide,'authors',item.authors.join('\n'),60,405,1160,95,32);
  text(slide,'question','How do optimisation gains change with workload and hardware?',60,565,1120,80,30);
 }else{
  text(slide,`slide-${n}-title`,item.title,60,28,1160,65,44,true);
  text(slide,'context',item.subtitle,60,100,1160,35,24,false,C.muted);
  if(item.kind==='setup'){
   table(slide,item.table,60,160,1160,230,[310,410,440],25);
   text(slide,'method-label','Our experiment sequence',60,420,1160,40,29,true);
   table(slide,[item.steps],60,475,1160,65,[232,232,232,232,232],25);
   text(slide,'controls',item.takeaway,60,575,1160,65,27);
  }else if(item.kind==='baseline'){
   table(slide,item.table,60,170,710,355,[430,280],25);
   text(slide,'observation-label','Observation',825,180,390,40,30,true);
   text(slide,'observation',item.observation,825,235,390,110,27);
   text(slide,'hypothesis-label','Hypothesis',825,380,390,40,30,true);
   text(slide,'hypothesis',item.hypothesis,825,435,390,110,27);
   text(slide,'profile-scope',item.takeaway,60,580,1160,85,26);
  }else if(item.kind==='experiment'){
   await figure(slide,item);
   table(slide,item.table,60,505,1160,135,[330,250,270,310],24);
   tableFooter(slide,item);
  }else if(item.kind==='phase'){
   await figure(slide,item,60,140,1160,350);
   table(slide,item.table,60,505,1160,135,[480,340,340],24);
   tableFooter(slide,item);
  }else if(item.kind==='slots'){
   if(item.table.length===3){
    await figure(slide,item,60,130,1160,360);
    table(slide,item.table,60,505,1160,135,[330,250,270,310],24);
   }else{
    await figure(slide,item,60,140,1160,320);
    table(slide,item.table,60,475,1160,175,[330,250,270,310],23);
   }
   tableFooter(slide,item);
  }else if(item.kind==='amdahl'){
   await figure(slide,item,60,140,1160,350);
   table(slide,item.table,60,505,1160,135,[400,380,380],24);
   tableFooter(slide,item);
  }else if(item.kind==='conclusion'){
   table(slide,item.table,60,165,1160,265,[270,390,500],27);
   item.statements.forEach((s,i)=>text(slide,'finding-'+i,s,60,465+66*i,1160,58,27));
  }else if(item.kind==='diagnostics'){
   table(slide,item.table,60,165,1160,290,[330,415,415],25);
   item.statements.forEach((s,i)=>text(slide,'scope-'+i,s,60,490+55*i,1160,50,25));
  }else if(item.kind==='definitions'){
   table(slide,item.table,60,160,1160,300,[350,810],25);
   item.statements.forEach((s,i)=>text(slide,'detail-'+i,s,60,490+57*i,1160,52,25));
  }
  tableSlides.push(n);
 }
 text(slide,'page-number',String(n),1214,691,38,22,16,false,C.muted);
 const speaker=item.backup?'Backup for questions.':`Presenter: ${item.presenter}. Suggested duration: ${item.seconds} seconds.`;
 slide.speakerNotes.text=speaker+'\n\n'+item.notes+'\n\nSources\n'+item.sources.join('\n')+(item.figure?'\nFigure: '+item.figure:'');
 const blob=await deck.export({slide,format:'png',scale:1});
 await fs.writeFile(path.join(previews,`slide-${String(n).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
 console.log('Authored slide',n,item.title);
}
const candidate=path.join(temporary,'candidate.pptx');
await(await PresentationFile.exportPptx(deck)).save(candidate);
const finalPath=path.join(ROOT,'output/presentation/HPC_LLM_Capstone_Presentation.pptx');
const result=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath,
 pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...tableSlides.flatMap(s=>['--require-native-table-slide',String(s)])],
 explicitTotalSlideCount:content.slides.length,requiredNativeTableOwnerSlides:tableSlides,requiredNativeChartOwnerSlides:[],
 fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,
 receiptPath:path.join(temporary,path.basename(finalPath)+'.validation.json')});
console.log('Finalized:',result.finalPath);console.log('Layout warnings:',result.presentationLayout.warning_count);
