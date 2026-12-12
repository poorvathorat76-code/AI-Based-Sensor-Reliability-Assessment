import {useEffect,useRef} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import type {Sensor} from './types';

const positions:Record<string,[number,number,number]>={
 PS1:[-3.4,1.25,0.8],PS2:[-2.1,1.65,0.8],PS3:[-0.7,1.25,0.8],PS4:[1.1,1.6,0.8],PS5:[2.4,1.25,0.8],PS6:[3.45,1.65,0.8],
 EPS1:[-4.0,0.8,-1.0],FS1:[-1.7,0.75,-1.0],FS2:[1.8,0.75,-1.0],TS1:[-3.2,0.55,1.8],TS2:[-1.2,0.55,1.8],TS3:[1.3,0.55,1.8],TS4:[3.2,0.55,1.8],VS1:[0,2.1,-1.1]
};
function pipe(scene:THREE.Scene,pts:THREE.Vector3[],color:number,r=.075){const curve=new THREE.CatmullRomCurve3(pts);const mesh=new THREE.Mesh(new THREE.TubeGeometry(curve,48,r,10,false),new THREE.MeshStandardMaterial({color,metalness:.28,roughness:.42}));scene.add(mesh);}
function box(scene:THREE.Scene,name:string,pos:[number,number,number],size:[number,number,number],color:number){const m=new THREE.Mesh(new THREE.BoxGeometry(...size),new THREE.MeshStandardMaterial({color,metalness:.18,roughness:.5}));m.position.set(...pos);m.castShadow=true;m.receiveShadow=true;m.userData.part=name;scene.add(m);return m;}
function cylinder(scene:THREE.Scene,name:string,pos:[number,number,number],radius:number,height:number,color:number,rotation=[0,0,0]){const m=new THREE.Mesh(new THREE.CylinderGeometry(radius,radius,height,32),new THREE.MeshStandardMaterial({color,metalness:.32,roughness:.38}));m.position.set(...pos);m.rotation.set(...rotation);m.castShadow=true;m.userData.part=name;scene.add(m);return m;}
function labelSprite(text:string){const canvas=document.createElement('canvas');canvas.width=256;canvas.height=64;const ctx=canvas.getContext('2d')!;ctx.fillStyle='rgba(255,255,255,.94)';ctx.strokeStyle='#cbd5e1';ctx.lineWidth=3;ctx.roundRect(3,3,250,58,12);ctx.fill();ctx.stroke();ctx.fillStyle='#26364a';ctx.font='bold 26px Arial';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(text,128,32);const texture=new THREE.CanvasTexture(canvas);const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthTest:false}));sprite.scale.set(1.0,.25,1);return sprite;}
export default function DigitalTwin3D({sensors,onSelect,selected}:{sensors:Sensor[];onSelect:(id:string)=>void;selected:string}){
 const host=useRef<HTMLDivElement>(null);const selectRef=useRef(onSelect);selectRef.current=onSelect;const sensorRef=useRef(sensors);sensorRef.current=sensors;const selectedRef=useRef(selected);selectedRef.current=selected;
 useEffect(()=>{
  const el=host.current;if(!el)return;
  const scene=new THREE.Scene();scene.background=new THREE.Color('#f4f7fb');scene.fog=new THREE.Fog('#f4f7fb',13,27);
  const camera=new THREE.PerspectiveCamera(43,el.clientWidth/el.clientHeight,.1,100);camera.position.set(8,7,10);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));renderer.setSize(el.clientWidth,el.clientHeight);renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;renderer.outputColorSpace=THREE.SRGBColorSpace;el.appendChild(renderer.domElement);
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.target.set(0,.8,0);controls.minDistance=6;controls.maxDistance=19;controls.maxPolarAngle=Math.PI*.49;
  scene.add(new THREE.HemisphereLight(0xffffff,0x8294a8,2.0));const light=new THREE.DirectionalLight(0xffffff,2.2);light.position.set(6,10,8);light.castShadow=true;scene.add(light);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(30,24),new THREE.MeshStandardMaterial({color:'#eef2f7',roughness:1}));floor.rotation.x=-Math.PI/2;floor.position.y=-.13;floor.receiveShadow=true;scene.add(floor);
  const grid=new THREE.GridHelper(18,18,0xd7e0ea,0xe5ebf2);grid.position.y=-.12;scene.add(grid);
  // Skid/base frame
  box(scene,'Machine skid',[0,.08,0],[9,.22,4.6],0x475569);
  // Reservoir and pump/motor group
  box(scene,'Oil reservoir',[-3.15,.85,-.65],[2.0,1.45,1.65],0xb8c8d8);
  box(scene,'Reservoir lid',[-3.15,1.62,-.65],[2.06,.12,1.7],0x71869b);
  cylinder(scene,'Hydraulic pump',[-.95,.8,-.55],.58,1.35,0x64748b,[0,0,Math.PI/2]);
  cylinder(scene,'Electric motor',[-.05,.8,-.55],.52,1.45,0x334155,[0,0,Math.PI/2]);
  cylinder(scene,'Accumulator',[2.65,1.4,-.55],.56,2.05,0x94a3b8);
  box(scene,'Control valve',[.95,.72,.85],[1.25,.95,.9],0x8fa4b8);
  box(scene,'Cooler',[3.35,.75,.85],[1.25,1.2,1.1],0x9bb7c9);
  box(scene,'Filter',[-1.85,.68,1.35],[.75,1.0,.72],0x9aaabd);
  // Main and cooling/filtration circuits, stylised to show topology rather than exact CAD geometry.
  pipe(scene,[new THREE.Vector3(-3.1,1.7,-.6),new THREE.Vector3(-2.1,2.1,-.6),new THREE.Vector3(-.9,2.1,-.6),new THREE.Vector3(.5,1.9,.8),new THREE.Vector3(2.6,2.0,-.55)],0x2787c7,.095);
  pipe(scene,[new THREE.Vector3(2.65,.45,-.55),new THREE.Vector3(2.65,.28,.9),new THREE.Vector3(3.35,.3,.9),new THREE.Vector3(3.35,1.35,.85)],0x16a6a0,.075);
  pipe(scene,[new THREE.Vector3(3.35,.25,.85),new THREE.Vector3(1.9,.22,1.6),new THREE.Vector3(-1.8,.25,1.35),new THREE.Vector3(-3.15,.25,.2)],0x16a6a0,.075);
  pipe(scene,[new THREE.Vector3(-3.15,.25,-.65),new THREE.Vector3(-2.4,.35,-.65),new THREE.Vector3(-1.55,.65,-.55)],0x64748b,.065);
  // Flow direction arrows as small cones.
  const arrowMat=new THREE.MeshStandardMaterial({color:0x2385c5});
  for(const p of [[-.25,2.02,-.55],[1.35,1.93,.1]] as [number,number,number][]){const a=new THREE.Mesh(new THREE.ConeGeometry(.13,.32,16),arrowMat);a.position.set(...p);a.rotation.z=-Math.PI/2;scene.add(a);}
  // Component labels
  const labels:[string,[number,number,number]][]=[['OIL TANK',[-3.15,1.9,-.65]],['PUMP',[-.95,1.7,-.55]],['MOTOR',[-.05,1.65,-.55]],['ACCUMULATOR',[2.65,2.55,-.55]],['VALVE',[.95,1.35,.85]],['COOLER',[3.35,1.55,.85]],['FILTER',[-1.85,1.3,1.35]]];
  labels.forEach(([t,p])=>{const s=labelSprite(t);s.position.set(...p);scene.add(s);});
  const nodes:THREE.Mesh[]=[];const nodeGeo=new THREE.SphereGeometry(.14,20,20);
  Object.entries(positions).forEach(([id,p])=>{const m=new THREE.Mesh(nodeGeo,new THREE.MeshStandardMaterial({color:0x16a085,emissive:0x0a4d40,emissiveIntensity:.18,roughness:.25}));m.position.set(...p);m.userData.sensorId=id;m.scale.setScalar(1);scene.add(m);nodes.push(m);const ring=new THREE.Mesh(new THREE.TorusGeometry(.2,.018,8,32),new THREE.MeshBasicMaterial({color:0x8aa0b7}));ring.position.copy(m.position);ring.rotation.x=Math.PI/2;scene.add(ring);});
  const raycaster=new THREE.Raycaster();const pointer=new THREE.Vector2();const onClick=(e:MouseEvent)=>{const rect=renderer.domElement.getBoundingClientRect();pointer.x=((e.clientX-rect.left)/rect.width)*2-1;pointer.y=-((e.clientY-rect.top)/rect.height)*2+1;raycaster.setFromCamera(pointer,camera);const hit=raycaster.intersectObjects(nodes)[0];if(hit?.object.userData.sensorId)selectRef.current(hit.object.userData.sensorId);};renderer.domElement.addEventListener('click',onClick);
  let frame=0;const animate=()=>{frame=requestAnimationFrame(animate);controls.update();const current=new Map<string,Sensor>(sensorRef.current.map(s=>[s.id,s] as [string,Sensor]));nodes.forEach(n=>{const s=current.get(n.userData.sensorId);const mat=n.material as THREE.MeshStandardMaterial;mat.color.set(s&&s.consistency_index<55?0xe58b38:0x16a085);mat.emissive.set(s&&s.consistency_index<55?0x70400d:0x0a4d40);n.scale.setScalar(n.userData.sensorId===selectedRef.current?1.35:1);});renderer.render(scene,camera);};animate();
  const resize=()=>{if(!el.clientWidth||!el.clientHeight)return;camera.aspect=el.clientWidth/el.clientHeight;camera.updateProjectionMatrix();renderer.setSize(el.clientWidth,el.clientHeight);};const observer=new ResizeObserver(resize);observer.observe(el);
  return()=>{cancelAnimationFrame(frame);observer.disconnect();renderer.domElement.removeEventListener('click',onClick);controls.dispose();renderer.dispose();el.removeChild(renderer.domElement);scene.traverse(o=>{if((o as THREE.Mesh).geometry)(o as THREE.Mesh).geometry.dispose();if((o as THREE.Mesh).material){const m=(o as THREE.Mesh).material;if(Array.isArray(m))m.forEach(x=>x.dispose());else (m as THREE.Material).dispose();}});};
 },[]);
 return <div className="twin-canvas" ref={host} aria-label="Interactive 3D hydraulic test rig. Drag to rotate, scroll to zoom, click a sensor node to inspect."/>;
}
